"""Run the trained FineGuard checkpoint on the bundled CSVs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from features import cached_encoder, tablegpt_encoder
from models import APAI, DFLF, predict
from preprocess import WEIGHTS, check_split, prepare


AGE_GROUPS = ("3-7", "8-12", "13-17", "18+")
DATA = Path(__file__).resolve().parent / "data"


@torch.inference_mode()
def run(device, tablegpt=None):
    state = torch.load(WEIGHTS / "fineguard.pt", map_location="cpu", weights_only=True)
    fusion = DFLF(kb_dim=92)
    classifier = APAI()
    fusion.load_state_dict(state["dflf"], strict=True)
    classifier.load_state_dict(state["apai"], strict=True)

    encoder = (tablegpt_encoder(tablegpt, state["pca"]) if tablegpt
               else cached_encoder(WEIGHTS / "semantic.npz"))
    split = tuple(torch.from_numpy(x) for x in prepare(DATA, encoder=encoder, sample=True))
    ids, labels, group = check_split(split)
    if not np.all(np.bincount(labels) == 5) or not np.all(np.bincount(group) == 2):
        raise ValueError("Expected five participants per group and two windows per participant")

    images, features = split[:2]
    probs = predict(fusion.to(device).eval(), classifier.to(device).eval(),
                    (images, features), group, device)
    if probs.shape != (len(ids), 4) or not np.allclose(probs.sum(1), 1):
        raise ValueError("Invalid model output")
    predicted = probs.argmax(axis=1)

    print("FineGuard | Curated examples")
    print(f"{'File':<14}{'Actual':<9}{'Predicted':<12}Result")
    for uid, truth, pred in zip(ids, labels, predicted):
        result = "Correct" if truth == pred else "Incorrect"
        print(f"user_{uid:02d}.csv   {AGE_GROUPS[truth]:<9}{AGE_GROUPS[pred]:<12}{result}")
    matched = int(np.sum(labels == predicted))
    print(f"Demo | {matched}/{len(ids)} correct")
    return probs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tablegpt", type=Path, help="Recompute semantic features with a local TableGPT-2-7B")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        run(torch.device("cuda" if torch.cuda.is_available() else "cpu"), args.tablegpt)
    except (OSError, ImportError, ValueError) as exc:
        parser.error(str(exc))
