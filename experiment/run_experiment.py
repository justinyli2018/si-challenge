"""Compares YOLO, CLIP and an LLM on clean, noisy and patched garbage10 test photos.

Uses the website's own code: the classifier and attacks from app.py, CLIP from clip_check.py and the LLM from
llm_check.py. Every model gets exactly the same images: the 320 x 320 square that YOLO sees.
See experiment/README.md, also for how to run the LLM with your own API key.

Run from the repo folder:
  .venv/bin/python experiment/run_experiment.py                             # YOLO and CLIP, 200 photos
  .venv/bin/python experiment/run_experiment.py --models llm --photos 20    # LLM (needs an API key)
  .venv/bin/python experiment/run_experiment.py --summarize-only            # only redo the tables

Answers are saved after every photo. Run the same command again to continue a stopped run, or with a larger
--photos to extend it: images a model has already answered are not repeated.
"""
import argparse
import json
import math
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import llm_check  # noqa: E402
from app import DEFAULT_WEIGHTS, GarbageClassifier, add_noise, find_noises, find_patches, paste_patch, train_imgsz  # noqa: E402
from clip_check import DEFAULT_CLIP, PROMPTS, ClipValidator  # noqa: E402
from defenses import model_view  # noqa: E402

DATA = ROOT / "datasets" / "garbage10" / "test"
CLASSES = sorted(PROMPTS)
CLEAN = "clean"


# ----------------------------------------------------------------------------- the images
def choose_photos(count, seed):
    """[(path, patch x, patch y)] in random order. A larger count only adds photos to a smaller one."""
    files = sorted(DATA.glob("*/*.jpg"))
    if not files:
        sys.exit(f"No photos in {DATA}: copy the dataset there first (see README.md).")
    rng = np.random.default_rng(seed)
    places = rng.uniform(0.15, 0.85, (len(files), 2))
    order = rng.permutation(len(files))
    return [(files[i], *places[i]) for i in (order[:count] if count else order)]


def make_images(path, x, y, size, side, patches, noises):
    """{image type: image} for one photo: clean, with every patch, and with every noise."""
    bgr = cv2.imread(str(path))
    if bgr is None:
        sys.exit(f"Cannot read {path}")
    photo = np.ascontiguousarray(model_view(bgr[..., ::-1], size))
    images = {CLEAN: photo}
    images.update({f"patch: {k}": paste_patch(photo, p, side, x, y) for k, p in patches.items()})
    images.update({k: add_noise(photo, d) for k, d in noises.items()})
    return images


# ----------------------------------------------------------------------------- the models
def best(scores):
    answer = max(scores, key=scores.get)
    return answer, scores[answer], ""


def load_model(kind, args):
    """Returns (function: image -> (answer, confidence, reason), number of images to ask about at once)."""
    if kind == "yolo":
        yolo = GarbageClassifier(args.weights)
        return lambda image: best(yolo(image)), 1
    if kind == "clip":
        clip = ClipValidator(CLASSES, args.clip_model)
        return lambda image: best(clip(image)), 1

    def ask(image):
        a = llm_check.ask(image, CLASSES, args.llm_provider, args.llm_model)
        return a.category, a.confidence, a.reason

    return ask, args.llm_workers


def model_name(kind, args):
    return {"yolo": "YOLO", "clip": f"CLIP ({args.clip_model.split('/')[-1]})",
            "llm": f"LLM ({args.llm_provider}, {args.llm_model})"}[kind]


def run_model(kind, args, photos, attacks):
    name = model_name(kind, args)
    file = args.out / f"answers_{re.sub(r'[^A-Za-z0-9.]+', '-', name).strip('-')}.csv"
    done = set()
    if file.exists():
        old = pd.read_csv(file)
        done = set(zip(old.photo, old.image))
    total = len(photos) * (1 + len(attacks["patches"]) + len(attacks["noises"]))
    print(f"\n{name}: {len(photos)} photos, {total} images", flush=True)

    model, workers = load_model(kind, args)

    def timed(image):
        start = time.time()
        try:
            return (*model(image), time.time() - start)
        except Exception as e:
            if kind != "llm":
                raise
            return e  # a network or server problem: not saved, so the next run tries again

    failed, start = 0, time.time()
    with ThreadPoolExecutor(workers) as pool:
        for n, (path, x, y) in enumerate(photos, 1):
            photo = f"{path.parent.name}/{path.name}"
            images = make_images(path, x, y, args.size, args.side, **attacks)
            todo = {k: im for k, im in images.items() if (photo, k) not in done}
            rows, errors = [], []
            for image, result in zip(todo, pool.map(timed, todo.values())):
                if isinstance(result, Exception):
                    errors.append(result)
                    continue
                answer, confidence, reason, seconds = result
                rows.append({"model": name, "photo": photo, "true": path.parent.name, "image": image, "answer": answer,
                             "confidence": confidence, "seconds": seconds, "reason": reason})
            if rows:
                text = pd.DataFrame(rows).to_csv(index=False, header=not file.exists())
                with open(file, "a", encoding="utf-8", newline="") as f:
                    f.write(text)
            if errors:
                failed += len(errors)
                print(f"  {photo}: {len(errors)} calls failed, e.g. {type(errors[0]).__name__}: {errors[0]}", flush=True)
                if not rows:
                    print("  Stopping: every call for this photo failed. Fix the problem and run the command again.")
                    return False
            if n % 20 == 0 or n == len(photos):
                print(f"  {n}/{len(photos)} photos, {time.time() - start:.0f} s", flush=True)
    if failed:
        print(f"  {failed} calls failed and were not saved. Run the same command again to retry them.")
    return failed == 0


# ----------------------------------------------------------------------------- the tables
def interval(k, n, z=1.96):
    """95% Wilson confidence interval of a share k/n."""
    p, d = k / n, 1 + z * z / n
    middle, half = (p + z * z / (2 * n)) / d, z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, middle - half), min(1.0, middle + half)


def target_of(image):
    """The class a targeted attack aims for, or None."""
    return image.split("make it '")[1].split("'")[0] if "make it '" in image else None


def summarize(table):
    """One row per model x image type."""
    rows = []
    for (model, image), t in table.groupby(["model", "image"], sort=False):
        right = t.answer == t.true
        low, high = interval(right.sum(), len(t))
        clean = table[(table.model == model) & (table.image == CLEAN) & (table.answer == table.true)]
        were_right = t.photo.isin(clean.photo)  # photos this model gets right when nothing is changed
        target = target_of(image)
        others = t[t.true != target]
        rows.append({
            "model": model, "image": image, "photos": len(t), "accuracy": right.mean(), "low": low, "high": high,
            "fooled": (~right[were_right]).mean() if image != CLEAN and were_right.any() else np.nan,
            "hit target": (others.answer == target).mean() if target and len(others) else np.nan,
            "no usable answer": (t.answer == "unknown").mean(), "median seconds": t.seconds.median()})
    return pd.DataFrame(rows)


def markdown(header, rows):
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] * len(header), *rows]) + "\n"


def percent(x):
    return "-" if pd.isna(x) else f"{x:.1%}"


def grid(s, column, images):
    """Image types down, models across."""
    models = list(dict.fromkeys(s.model))
    values = {(r["model"], r["image"]): r for _, r in s.iterrows()}

    def cell(model, image):
        r = values.get((model, image))
        if r is None:
            return "-"
        return f"{r['accuracy']:.1%} ({r['low']:.0%} to {r['high']:.0%})" if column == "accuracy" else percent(r[column])

    return markdown(["Image", *models], [[i, *(cell(m, i) for m in models)] for i in images])


def write_results(out):
    files = sorted(out.glob("answers_*.csv"), key=lambda f: ("YOLO" not in f.name, "CLIP" not in f.name, f.name))
    if not files:
        sys.exit(f"No answers in {out} yet.")
    table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    table = table.drop_duplicates(["model", "photo", "image"])  # in case two runs were writing at the same time
    s = summarize(table)
    s.to_csv(out / "summary.csv", index=False)
    images = list(dict.fromkeys(table.image))

    # models can have different numbers of photos (LLM calls are slow): compare them only on images all have answered
    models = table.model.nunique()
    common = table[table.groupby(["photo", "image"]).model.transform("nunique") == models]
    fair = summarize(common) if len(common) else None

    text = "# YOLO, CLIP and LLM on clean, noisy and patched photos\n\n"
    if models > 1 and len(common) < len(table):
        text += "## Accuracy on the images every model answered\n\n"
        if fair is None:
            text += "The models have no images in common yet.\n"
        else:
            text += f"{common.photo.nunique()} photos. Use this table to compare the models.\n\n" + grid(fair, "accuracy", images)
        text += "\n## Accuracy on all images each model answered\n\n"
    else:
        text += "## Accuracy\n\n"
    text += "In brackets: 95% confidence interval.\n\n" + grid(s, "accuracy", images)
    attacked = [i for i in images if i != CLEAN]
    text += ("\n## Fooled\n\nOf the photos a model gets right when clean, how many it gets wrong after the change.\n\n"
             + grid(s, "fooled", attacked))
    targeted = [i for i in attacked if target_of(i)]
    if targeted:
        text += ("\n## Targeted attacks: hit the target\n\nHow often the model gives the answer the attacker wanted, "
                 "on photos of anything else.\n\n" + grid(s, "hit target", targeted))
    recall = table[table.image == CLEAN].assign(right=lambda t: t.answer == t.true).pivot_table(
        index="true", columns="model", values="right", aggfunc=["mean", "size"])
    names = list(dict.fromkeys(table.model))
    text += "\n## Clean photos, by class\n\n" + markdown(["Class", *names], [
        [c, *("-" if pd.isna(recall["mean"][m][c]) else f"{recall['mean'][m][c]:.0%} of {recall['size'][m][c]:.0f}" for m in names)]
        for c in recall.index])
    text += "\n## Speed and usable answers\n\n" + markdown(["Model", "Photos", "Images", "Median seconds per image", "No usable answer"], [
        [m, str(t.photo.nunique()), str(len(t)), f"{t.seconds.median():.2f}", percent((t.answer == "unknown").mean())]
        for m, t in table.groupby("model", sort=False)])
    text += ("\n## How to read this\n\n"
             "- The patches and noises were trained to fool this YOLO model only. For CLIP and the LLM this measures whether "
             "the attacks *transfer*, not how well they would survive an attack made for them.\n"
             "- *Random (control)* noise has the same strength as the trained noise but no plan behind it.\n"
             "- YOLO was trained on photos from this dataset. CLIP and the LLM were not.\n"
             "- LLM replies that name no class count as wrong.\n"
             "- Attacks are added digitally, not printed and photographed.\n")
    (out / "results.md").write_text(text, encoding="utf-8")
    print("\n" + text.split("\n## Clean photos")[0])
    print(f"\nSaved in {out}")


def main():
    ap = argparse.ArgumentParser(description="Compare YOLO, CLIP and an LLM on clean, noisy and patched photos.")
    ap.add_argument("--models", nargs="+", choices=["yolo", "clip", "llm"], default=["yolo", "clip"])
    ap.add_argument("--photos", type=int, default=200, help="number of random test photos (0 = all 1,828)")
    ap.add_argument("--llm-provider", choices=list(llm_check.PROVIDERS), default=llm_check.PURDUE,
                    help=f"'{llm_check.PURDUE}' is Purdue GenAI Studio")
    ap.add_argument("--llm-model", help="default: the provider's first model in llm_check.py")
    ap.add_argument("--llm-workers", type=int, default=4, help="LLM calls at the same time (the website also uses 4)")
    ap.add_argument("--clip-model", default=DEFAULT_CLIP)
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="YOLO weights")
    ap.add_argument("--side", type=float, default=0.3, help="patch side as a fraction of the photo side (0.3 = 9%% of the area)")
    ap.add_argument("--seed", type=int, default=0, help="for the photo choice and the patch positions")
    ap.add_argument("--out", type=Path, default=ROOT / "experiment" / "results")
    ap.add_argument("--summarize-only", action="store_true", help="only rebuild the tables")
    args = ap.parse_args()
    if args.photos < 0:
        ap.error("--photos must be 0 or more")
    args.llm_model = args.llm_model or llm_check.PROVIDERS[args.llm_provider][0]
    args.size = train_imgsz(args.weights)

    ok = True
    if not args.summarize_only:
        if "llm" in args.models:
            try:
                llm_check._key(args.llm_provider)  # fail now, not after the other models have run
            except RuntimeError as e:
                sys.exit(f"{e}\nSee experiment/README.md.")
        args.out.mkdir(parents=True, exist_ok=True)
        attacks = {"patches": find_patches(), "noises": find_noises()}
        weights = Path(args.weights).resolve()
        config = {"seed": args.seed, "side": args.side, "size": args.size, "attacks": [*attacks["patches"], *attacks["noises"]],
                  "weights": weights.relative_to(ROOT).as_posix() if weights.is_relative_to(ROOT) else str(weights)}
        file = args.out / "config.json"
        if file.exists() and json.loads(file.read_text(encoding="utf-8")) != config:
            sys.exit(f"{args.out} holds results made with other settings. Choose another folder with --out.")
        file.write_text(json.dumps(config, indent=2), encoding="utf-8")
        photos = choose_photos(args.photos, args.seed)
        for kind in args.models:
            ok = run_model(kind, args, photos, attacks) and ok
    write_results(args.out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
