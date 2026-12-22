"""How well does each defense on the website work? Writes runs/safety_eval/results.md.

For random test photos, clean and attacked, we count how often the site gives a right answer, a wrong
answer, or says "Not sure".

Run:   .venv/bin/python scripts/safety_eval.py --workers 5     (needs datasets/garbage10/test)
"""
import argparse
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import DEFAULT_WEIGHTS, GarbageClassifier, add_noise, find_noises, find_patches, paste_patch  # noqa: E402
from defenses import model_view  # noqa: E402
from heatmap import compute_heat  # noqa: E402
from recycling_rules import NOT_SURE  # noqa: E402
from safety_checks import EXPLANATIONS, check  # noqa: E402


def run(jobs):
    """jobs: [(photo path, patch x, patch y)]. Returns a Counter of (defense, photo type, outcome)."""
    torch.set_num_threads(3)
    classifier, count = GarbageClassifier(DEFAULT_WEIGHTS), Counter()
    noises = {k: v for k, v in find_noises().items() if "±8/" in k and "random" not in k}
    for path, x, y in jobs:
        photo = model_view(cv2.imread(str(path))[..., ::-1].copy(), classifier.imgsz)
        versions = [("normal", photo)]
        versions += [("patch", paste_patch(photo, p, 0.3, x, y)) for p in find_patches().values()]
        versions += [("noise", add_noise(photo, n)) for n in noises.values()]
        for kind, image in versions:
            heat, view, scores = compute_heat(classifier, image)
            for defense in EXPLANATIONS:
                decision, material, _, _ = check(defense, classifier, view, heat, scores)
                right = "right" if material == path.parent.name else "wrong"
                count[defense, kind, "not sure" if decision == NOT_SURE else right] += 1
    return count


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, default=240)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=1, help="processes to run at once (each uses 3 CPU cores)")
    args = ap.parse_args()

    files = sorted((ROOT / "datasets" / "garbage10" / "test").glob("*/*.jpg"))
    rng = np.random.default_rng(args.seed)
    picked = rng.choice(len(files), args.photos, replace=False)
    places = rng.uniform(0.15, 0.85, (args.photos, 2))
    jobs = [(files[i], x, y) for i, (x, y) in zip(picked, places)]
    with ProcessPoolExecutor(args.workers) as pool:
        count = sum(pool.map(run, [jobs[k::args.workers] for k in range(args.workers)]), Counter())

    def percent(defense, kind, outcome):
        total = sum(count[defense, kind, o] for o in ("right", "wrong", "not sure"))
        return f"{count[defense, kind, outcome] / total:.0%}"

    text = ("| Defense | Wrong answers: normal photos | Wrong answers: patch | Wrong answers: faint noise | \"Not sure\" on normal photos |\n"
            "|---|---|---|---|---|\n")
    for d in EXPLANATIONS:
        text += f"| {d} | {percent(d, 'normal', 'wrong')} | {percent(d, 'patch', 'wrong')} | {percent(d, 'noise', 'wrong')} | {percent(d, 'normal', 'not sure')} |\n"
    text += (f"\nMeasured on {args.photos} random test photos, each also attacked with both patches (9% of the photo, "
             "random place) and both faint noises (±8 out of 255).\n")
    out = ROOT / "runs" / "safety_eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.md").write_text(text)
    print(text)
    for d in EXPLANATIONS:
        print(d, {k: percent(d, k, "right") for k in ("normal", "patch", "noise")}, "right")
