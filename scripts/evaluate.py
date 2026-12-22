"""Evaluate a trained classifier on the held-out test split, using the exact
preprocessing the GUI uses. Prints accuracy, per-class precision/recall and a
confusion matrix, and saves the matrix as a PNG next to the weights."""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import DEFAULT_WEIGHTS, GarbageClassifier  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--data", default=str(ROOT / "datasets" / "garbage10" / "test"))
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size the model was trained at")
    ap.add_argument("--png", default=None, help="confusion matrix output path (default: next to the run)")
    args = ap.parse_args()

    clf = GarbageClassifier(args.weights, args.imgsz)
    print(f"Model {args.weights} at {clf.imgsz}px")
    names = clf.names
    n = len(names)
    cm = np.zeros((n, n), int)  # rows = true, cols = predicted
    present = [c for c in names if (Path(args.data) / c).is_dir()]
    missing = sorted({d.name for d in Path(args.data).iterdir() if d.is_dir()} - set(names))
    if missing:
        print(f"Note: model has no class for {missing}; those test folders are skipped.")
    for ti, cls in enumerate(names):
        if cls not in present:
            continue
        for p in sorted((Path(args.data) / cls).glob("*.jpg")):
            rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
            scores = clf(rgb)
            cm[ti, names.index(max(scores, key=scores.get))] += 1

    acc = np.trace(cm) / cm.sum()
    print(f"Test images: {cm.sum()}   Top-1 accuracy: {acc:.4f}\n")
    print(f"{'class':10s} {'precision':>9s} {'recall':>7s} {'n':>5s}")
    for i, c in enumerate(names):
        if c not in present:
            continue
        prec = cm[i, i] / max(cm[:, i].sum(), 1)
        rec = cm[i, i] / max(cm[i].sum(), 1)
        print(f"{c:10s} {prec:9.3f} {rec:7.3f} {cm[i].sum():5d}")
    print("\nConfusion matrix (rows=true, cols=pred):")
    print(" " * 10 + "".join(f"{c[:6]:>7s}" for c in names))
    for i, c in enumerate(names):
        print(f"{c:10s}" + "".join(f"{v:7d}" for v in cm[i]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(4 + 0.6 * n, 3.5 + 0.5 * n))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n), names, rotation=45, ha="right")
    ax.set_yticks(range(n), names)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Test confusion matrix (acc {acc:.1%})")
    fig.tight_layout()
    out = Path(args.png) if args.png else Path(args.weights).parent.parent / "test_confusion_matrix.png"
    fig.savefig(out, dpi=120)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
