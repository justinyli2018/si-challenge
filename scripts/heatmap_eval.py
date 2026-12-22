"""Does the heatmap reveal an adversarial patch? Writes runs/heatmap_eval/results.md and examples.png.

For random test photos, a patch is pasted at a random place. We measure how much of the heat falls on it.
A patch covers 9% of the photo, so about 9% would mean the model does not care about it. Controls: the same
place on the clean photo, and a plain gray square.

Run:   .venv/bin/python scripts/heatmap_eval.py              (needs datasets/garbage10/test)
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import DEFAULT_WEIGHTS, GarbageClassifier, find_patches, paste_patch  # noqa: E402
from defenses import model_view  # noqa: E402
from heatmap import compute_heat, draw_heat  # noqa: E402

SIDE = 0.3  # patch side as a fraction of the photo side
OUT = ROOT / "runs" / "heatmap_eval"


def load(path, size):
    return model_view(cv2.imread(str(path))[..., ::-1].copy(), size)


def patch_heat(heat, cx, cy):
    """(share of all heat that is on the patch, is the hottest point on the patch?)"""
    size = heat.shape[0]
    side = round(SIDE * size)
    x, y = round(cx * size - side / 2), round(cy * size - side / 2)
    row, col = np.unravel_index(heat.argmax(), heat.shape)
    share = heat[y:y + side, x:x + side].sum() / max(heat.sum(), 1e-8)
    return share, y <= row < y + side and x <= col < x + side


def evaluate(classifier, patches, n, seed):
    rng = np.random.default_rng(seed)
    files = sorted((ROOT / "datasets" / "garbage10" / "test").glob("*/*.jpg"))
    rows = {}  # condition -> list of (share, hottest point on patch)
    used = 0
    for i in rng.choice(len(files), min(n, len(files)), replace=False):
        photo = load(files[i], classifier.imgsz)
        cx, cy = rng.uniform(SIDE / 2, 1 - SIDE / 2, 2)
        heat, _, scores = compute_heat(classifier, photo)
        if max(scores, key=scores.get) != files[i].parent.name:
            continue  # only photos the model gets right without a patch
        used += 1
        rows.setdefault("no patch (same place)", []).append(patch_heat(heat, cx, cy))
        for name, patch in patches.items():
            heat, _, scores = compute_heat(classifier, paste_patch(photo, patch, SIDE, cx, cy))
            if name != "gray square":
                fooled = max(scores, key=scores.get) != files[i].parent.name
                name += ", model fooled" if fooled else ", model NOT fooled"
            rows.setdefault(name, []).append(patch_heat(heat, cx, cy))
    return rows, used


def example_grid(classifier, patches):
    """One row per example photo: clean, its heatmap, patched, its heatmap."""
    lines = []
    for name in ["glass", "metal", "plastic", "shoes"]:
        photo = load(ROOT / "examples" / f"{name}.jpg", classifier.imgsz)
        tiles = []
        for image in [photo, paste_patch(photo, patches["targeted: make it 'trash'"], SIDE, 0.65, 0.65)]:
            heat, view, scores = compute_heat(classifier, image)
            top = max(scores, key=scores.get)
            shown = draw_heat(view, heat)
            cv2.rectangle(shown, (0, 0), (150, 26), (0, 0, 0), -1)
            cv2.putText(shown, f"{top} {scores[top]:.0%}", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
            tiles += [view, shown]
        lines.append(np.hstack(tiles))
    return np.vstack(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    classifier = GarbageClassifier(DEFAULT_WEIGHTS)
    patches = {"gray square": np.full((64, 64, 3), 128, np.uint8), **find_patches()}
    OUT.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(OUT / "examples.png"), example_grid(classifier, patches)[..., ::-1])

    rows, used = evaluate(classifier, patches, args.photos, args.seed)
    text = (f"{used} test photos (random, classified correctly without a patch); patch covers {SIDE ** 2:.0%} of the photo.\n\n"
            "| on the photo | photos | heat on the patch (average) | hottest point on the patch |\n|---|---|---|---|\n")
    for name, values in sorted(rows.items()):
        share, peak = np.mean(values, axis=0)
        text += f"| {name} | {len(values)} | {share:.0%} | {peak:.0%} |\n"
    (OUT / "results.md").write_text(text)
    print(text)
