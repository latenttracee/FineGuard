"""Check the FineGuard sample or train both stages on synthetic or prepared data."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from models import APAI, DFLF, embed, predict
from preprocess import check_split, synthetic


def sample_group(pool, k=64):
    if len(pool) < k:
        return pool[torch.randint(len(pool), (k,))]
    return pool[torch.randperm(len(pool))[:k]]


def train(train_split, epochs, device, pretrained=False):
    images, kb, y, _ = train_split
    fusion = DFLF(kb.shape[1], pretrained).to(device)
    optimizer = torch.optim.Adam(fusion.parameters(), lr=1e-3)
    weights = 1.0 / y.bincount()[y]
    sampler = WeightedRandomSampler(weights, len(y), replacement=True)
    batch_size = 32 if device.type == "cuda" else 8
    loader = DataLoader(TensorDataset(images, kb, y), batch_size=batch_size, sampler=sampler)
    print(f"Training DFLF on {device} (epochs={epochs[0]})", flush=True)
    for _ in range(epochs[0]):
        for image, features, label in loader:
            optimizer.zero_grad()
            loss = fusion.loss(image.to(device), features.to(device), label.to(device))
            loss.backward()
            optimizer.step()

    bank = embed(fusion, train_split, device)
    print(f"Training APAI on {len(bank)} windows (epochs={epochs[1]})", flush=True)
    classifier = APAI().to(device)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=1e-3)
    pools = [torch.where(y == c)[0] for c in range(4)]
    for epoch in range(1, epochs[1] + 1):
        for _ in range(max(1, len(y) // 256)):
            indices = torch.cat([sample_group(pool) for pool in pools])
            optimizer.zero_grad()
            loss = classifier.loss(bank[indices].to(device), y[indices].to(device), epoch)
            loss.backward()
            optimizer.step()
    return fusion, classifier.eval()


def report(name, y, probs):
    """Macro F1, one-vs-rest AUC and nearest-point EER at participant level."""
    auc, eer = [], []
    for c, score in enumerate(probs.T):
        auc.append(roc_auc_score(y == c, score))
        fpr, tpr, _ = roc_curve(y == c, score)
        fnr = 1 - tpr
        i = np.argmin(abs(fpr - fnr))
        eer.append((fpr[i] + fnr[i]) / 2)
    f1 = f1_score(y, probs.argmax(1), average="macro")
    print(f"{name}  F1={f1:.3f}  AUC={np.mean(auc):.3f}  EER={np.mean(eer):.3f}")


def load_split(path):
    return tuple(
        torch.from_numpy(np.load(path / f"{key}.npy", mmap_mode="c", allow_pickle=False))
        for key in ("image", "kb", "y", "user")
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With no arguments, train on synthetic data. The bundled CSVs are used only by --sample.",
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--sample", action="store_true", help="Check the 20 test CSVs offline without training")
    source.add_argument("--data", type=Path, help="Root directory of prepared train/ and test/ arrays")
    parser.add_argument("--epochs", type=int, nargs=2, metavar=("DFLF", "APAI"),
                        help="Training epochs per stage (default: 1 3)")
    parser.add_argument("--pretrained", action="store_true", help="Download ImageNet weights for training")
    args = parser.parse_args()
    if args.sample and (args.epochs or args.pretrained):
        parser.error("--epochs and --pretrained apply only to training")
    epochs = args.epochs or (1, 3)
    if min(epochs) < 1:
        parser.error("Epoch counts must be positive")
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        if args.sample:
            from test import run
            return run(device)
        if args.data:
            train_split = load_split(args.data / "train")
            test_split = load_split(args.data / "test")
        else:
            print("Synthetic training demo. Scores describe artificial signals only.", flush=True)
            train_split = synthetic(per_group=40, windows=1, offset=0)
            test_split = synthetic(per_group=10, windows=2, offset=160)
        train_ids, _, _ = check_split(train_split)
        test_ids, labels, group = check_split(test_split)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if np.intersect1d(train_ids, test_ids).size:
        parser.error("Participant overlap between train and test")
    if train_split[1].shape[1] != test_split[1].shape[1]:
        parser.error("Knowledge feature dimensions differ across splits")
    print(f"Test participants per group: {np.bincount(labels).tolist()}")
    fusion, classifier = train(train_split, epochs, device, args.pretrained)
    probs = predict(fusion, classifier, test_split, group, device)
    report("Four groups", labels, probs)
    binary = np.column_stack((probs[:, :3].sum(1), probs[:, 3]))
    report("Child/adult", (labels == 3).astype(int), binary)


if __name__ == "__main__":
    main()
