"""Prepare paired waveform images and knowledge features from sensor records."""

import argparse
import csv
import gzip
from io import BytesIO
from itertools import groupby
from pathlib import Path

import numpy as np
import torch

from features import cached_encoder, tablegpt_encoder, window_features


WEIGHTS = Path(__file__).resolve().parent / "weights"
WINDOW_SIZE = 50
HEADER = "user,y,record,time_ms,acc_x,acc_y,acc_z,gyr_x,gyr_y,gyr_z,pitch,yaw,roll"


def read_records(path):
    """Read a sorted CSV and keep all readings from a record together."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        rows = csv.reader(source)
        if next(rows, None) != HEADER.split(","):
            raise ValueError(f"Expected header {HEADER} in {path.name}")

        def key(row):
            if len(row) != 13:
                raise ValueError(f"Expected 13 fields on line {rows.line_num} of {path.name}")
            return int(row[0]), int(row[2])

        previous = None
        for (user, record), chunk in groupby(filter(bool, rows), key):
            if previous is not None and (user, record) <= previous:
                raise ValueError(f"Sort {path.name} by user, record and time")
            if previous is None or user != previous[0]:
                label = None
            previous = (user, record)
            data = []
            for row in chunk:
                y = int(row[1])
                if y not in range(4) or (label is not None and label != y):
                    raise ValueError("Each participant needs one label in 0..3")
                label = y
                data.append([float(v) if v.strip() else np.nan for v in row[3:]])
            yield user, label, record, np.asarray(data)


def split_windows(path, size, *, sample=False):
    """Never mix participants. Validate the release layout only in sample mode."""
    if size < 1:
        raise ValueError("The window size must be positive")
    directory = path.is_dir()
    files = sorted(path.glob("*.csv")) if directory else [path]
    if sample and [f.name for f in files] != [f"user_{i:02d}.csv" for i in range(1, 21)]:
        raise ValueError("Expected data/user_01.csv through data/user_20.csv")
    seen = set()
    readings = 0
    for index, file in enumerate(files, start=1):
        groups = groupby(read_records(file), key=lambda row: row[0])
        participants = 0
        for user, records in groups:
            participants += 1
            if directory and participants > 1:
                raise ValueError(f"Multiple participants in {file.name}")
            if user in seen:
                raise ValueError("A participant occurs in multiple files")
            seen.add(user)
            pending = []
            valid = 0
            for _, label, number, x in records:
                if sample and (user != index or number != valid or x[0, 0] != 0):
                    raise ValueError(f"Unexpected participant, record or start time in {file.name}")
                if len(x) < 4 or not np.isfinite(x).all() or np.any(np.diff(x[:, 0]) <= 0):
                    if sample:
                        raise ValueError(f"Invalid sensor record in {file.name}")
                    continue
                readings += len(x)
                valid += 1
                pending.append(x)
                if len(pending) == size:
                    yield user, label, pending
                    pending = []
            if valid < size:
                raise ValueError(f"A participant in {file.name} has fewer than {size} valid records")
            if sample and valid != 100:
                raise ValueError(f"Expected 100 records in {file.name}")
        if not participants:
            raise ValueError(f"No sensor records in {file.name}")
    if sample and readings != 51878:
        raise ValueError("Expected 51,878 sensor readings in the bundled sample")


def waveform(records):
    """Plot six motion axes and return a channel-first 224 x 224 RGB image."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from PIL import Image

    signals = np.concatenate(list(records), axis=0)
    fig = Figure(figsize=(2, 3), dpi=100)
    FigureCanvasAgg(fig)
    for ax, start in zip(fig.subplots(2, 1), (1, 4)):
        ax.plot(signals[:, start:start + 3], color="black", linestyle="-", linewidth=1)
        ax.set_axis_off()
    fig.tight_layout()

    # JPEG encoding is part of the training input pipeline.
    with BytesIO() as buffer:
        fig.savefig(buffer, format="jpg", dpi=200, bbox_inches="tight", pad_inches=0)
        with Image.open(buffer) as image:
            rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            return np.asarray(rgb).transpose(2, 0, 1).copy()


def paired(records, encoder=None):
    """Build both branches from exactly the same records."""
    kb = window_features(records)
    if encoder is not None:
        kb = np.concatenate((encoder(records), kb))
    if not np.isfinite(kb).all():
        raise ValueError("Non-finite knowledge features")
    return waveform(records), kb


def arrays(images, features, labels, users):
    return (np.asarray(images, dtype=np.uint8), np.asarray(features, dtype=np.float32),
            np.asarray(labels, dtype=np.int64), np.asarray(users, dtype=np.int64))


def prepare(path, size=WINDOW_SIZE, encoder=None, *, sample=False):
    """Convert one CSV split into aligned image, feature, label and user arrays."""
    images, features, labels, users = [], [], [], []
    for user, label, records in split_windows(path, size, sample=sample):
        image, kb = paired(records, encoder)
        images.append(image)
        features.append(kb)
        labels.append(label)
        users.append(user)
    if not images:
        raise ValueError("No complete windows found")
    return arrays(images, features, labels, users)


def check_split(split):
    images, kb, y, users = split
    if y.ndim != 1 or users.shape != y.shape or y.dtype != torch.long or users.dtype != torch.long:
        raise ValueError("Expected int64 labels and participant IDs of shape [N]")
    if images.shape != (len(y), 3, 224, 224) or images.dtype != torch.uint8:
        raise ValueError("Expected uint8 images of shape [N, 3, 224, 224]")
    if kb.ndim != 2 or len(kb) != len(y) or kb.shape[1] == 0 or kb.dtype != torch.float32:
        raise ValueError("Expected float32 knowledge features of shape [N, D]")
    if not all(torch.isfinite(chunk).all() for chunk in kb.split(1024)):
        raise ValueError("Knowledge features must be finite")
    if y.unique().tolist() != [0, 1, 2, 3]:
        raise ValueError("Each split must contain all four groups, numbered 0 to 3")
    ids, first, group = np.unique(users.numpy(), return_index=True, return_inverse=True)
    labels = y.numpy()[first]
    if not np.array_equal(labels[group], y.numpy()):
        raise ValueError("Each participant must have a single label")
    return ids, labels, group


def synthetic(per_group, windows, offset):
    """Use four toy tilt intervals as stand-ins for the four age groups."""
    rng = np.random.default_rng(offset)
    time = np.arange(WINDOW_SIZE * 8) / 60
    images, features, labels, users = [], [], [], []
    for user in range(4 * per_group):
        label = user // per_group
        angle = (label + rng.random() - 2) * np.pi / 4
        rate = rng.uniform(0.5, 1.5)
        for _ in range(windows):
            phase = rng.uniform(0, 2 * np.pi, 6)
            motion = np.sin(2 * np.pi * rate * time[:, None] + phase)
            motion += rng.normal(0, 0.1, motion.shape)
            motion[:, :3] *= 0.3
            motion[:, 0] += np.sin(angle)
            motion[:, 2] += np.cos(angle)
            angles = rng.normal(0, 0.03, (len(time), 3)) + [angle, 0, 0]
            record = np.column_stack((time * 1000, motion, angles))
            image, kb = paired(np.split(record, WINDOW_SIZE))
            images.append(image)
            features.append(kb)
            labels.append(label)
            users.append(user + offset)
    return tuple(torch.from_numpy(x) for x in arrays(images, features, labels, users))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory of participant CSVs or a single CSV")
    parser.add_argument("output", type=Path, help="New directory for this split")
    parser.add_argument("--records", type=int, default=WINDOW_SIZE,
                        help="Valid records per window (default: %(default)s)")
    semantic = parser.add_mutually_exclusive_group()
    semantic.add_argument("--tablegpt", type=Path, help="Local TableGPT-2-7B directory")
    semantic.add_argument("--cached", action="store_true", help="Use bundled TableGPT sample features")
    args = parser.parse_args()
    if args.records < 1 or args.output.exists():
        parser.error("Choose a positive record count and a new output directory")
    if not args.input.exists():
        parser.error(f"Input does not exist: {args.input}")
    if args.tablegpt and not args.tablegpt.is_dir():
        parser.error("--tablegpt requires a local model directory")
    try:
        encoder = None
        if args.tablegpt:
            state = torch.load(WEIGHTS / "fineguard.pt", map_location="cpu", weights_only=True)
            encoder = tablegpt_encoder(args.tablegpt, state["pca"])
        elif args.cached:
            encoder = cached_encoder(WEIGHTS / "semantic.npz")
        data = prepare(args.input, args.records, encoder)
    except (ImportError, OSError, ValueError) as exc:
        parser.error(str(exc))
    args.output.mkdir(mode=0o700, parents=True)
    for key, values in zip(("image", "kb", "y", "user"), data):
        np.save(args.output / f"{key}.npy", values, allow_pickle=False)
    images, features, _, users = data
    print(f"{len(set(users))} participants, {len(images)} windows, {features.shape[1]} features")


if __name__ == "__main__":
    main()
