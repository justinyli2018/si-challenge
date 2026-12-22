"""How well do the input-processing filters (defenses.py) undo the adversarial attacks?

For every filter setting below, on the held-out test split (model view, 320x320):
  * clean accuracy (the price of the filter on normal photos)
  * accuracy under the trained universal noises (runs/adv_noise/*) and the untargeted patch
    (runs/adv_patches/untargeted, 9% of the image, random position, digital)
  * for the targeted ("make it trash") noises: how many non-trash photos still end up as 'trash'
The attacks were trained without knowing about the filter (a non-adaptive test): an attacker who knows the
filter can usually train through it, so treat good numbers here as an upper bound on robustness.

Usage:
  python scripts/defense_eval.py                 # -> runs/defense_eval/results.csv, results.md
  python scripts/defense_eval.py --quick         # 300 test photos, for a fast look
"""
import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adv_patch import DEFAULT_WEIGHTS, ROOT, apply_patch, classify, load_model, load_split, make_transformer, read_patch  # noqa: E402
from adv_patch_gen.utils.patch import PatchApplier  # noqa: E402  (on sys.path via adv_patch)
from adv_noise import add_noise, read_noise  # noqa: E402

sys.path.insert(0, str(ROOT))
from defenses import FILTERS  # noqa: E402

OUT = ROOT / "runs" / "defense_eval"

SETTINGS = [  # (label, filter name, params); params not given take the GUI defaults
    ("none", None, {}),
    ("bit depth 5", "Bit-depth reduction (feature squeezing)", {"bits": 5}),
    ("bit depth 3", "Bit-depth reduction (feature squeezing)", {"bits": 3}),
    ("JPEG q75", "Image compression (JPEG / WebP)", {"quality": 75}),
    ("JPEG q50", "Image compression (JPEG / WebP)", {"quality": 50}),
    ("JPEG q25", "Image compression (JPEG / WebP)", {"quality": 25}),
    ("WebP q50", "Image compression (JPEG / WebP)", {"fmt": "WebP", "quality": 50}),
    ("rescale 0.5", "Resolution reduction (shrink + enlarge)", {"scale": 0.5}),
    ("FFT low-pass 0.3", "Frequency-domain filter (FFT)", {"cutoff": 0.3}),
    ("FFT low-pass 0.15", "Frequency-domain filter (FFT)", {"cutoff": 0.15}),
    ("Gaussian blur s1", "Gaussian blur", {"sigma": 1.0}),
    ("Gaussian blur s2", "Gaussian blur", {"sigma": 2.0}),
    ("median 3", "Spatial smoothing: median filter", {"kernel": 3}),
    ("median 5", "Spatial smoothing: median filter", {"kernel": 5}),
    ("mean 3", "Spatial smoothing: mean (box) filter", {"kernel": 3}),
    ("bilateral 7/50/5", "Spatial smoothing: bilateral filter", {}),
    ("non-local means h10", "Spatial smoothing: non-local means", {"h": 10}),
    ("autoencoder", "Encoder/decoder (denoising autoencoder)", {}),
    ("autoencoder blend 0.5", "Encoder/decoder (denoising autoencoder)", {"blend": 0.5}),
    ("JPEG q50 + median 3", ["Image compression (JPEG / WebP)", "Spatial smoothing: median filter"],
     [{"quality": 50}, {"kernel": 3}]),
]


def make_filter(names, params):
    if names is None:
        return None
    if isinstance(names, str):
        names, params = [names], [params]
    steps = []
    for n, p in zip(names, params):
        kw = {q.key: q.default for q in FILTERS[n].params}
        kw.update(p)
        steps.append((FILTERS[n], kw))

    def f(img):
        for fn, kw in steps:
            img = fn(img, **kw)
        return img
    return f


def attacked_sets(x, dev, size):
    """{condition: uint8 [N,3,S,S] images} for clean, each trained noise and the untargeted patch."""
    sets = {"clean": x}
    cfgs = sorted((ROOT / "runs" / "adv_noise").glob("*/config.json"), key=lambda f: (json.loads(f.read_text())["mode"], json.loads(f.read_text())["eps"]))
    for cfg_file in cfgs:
        cfg = json.loads(cfg_file.read_text())
        d = read_noise(cfg_file.parent / "noise.png", dev)
        out = [(add_noise(x[i:i + 256].to(dev), d) * 255).round().byte().cpu() for i in range(0, len(x), 256)]
        sets[cfg_file.parent.name] = torch.cat(out)
    p = ROOT / "runs" / "adv_patches" / "untargeted" / "patch.png"
    if p.exists():
        patch = read_patch(p, dev)
        torch.manual_seed(0)
        np.random.seed(0)
        pt, pa = make_transformer(0.3, dev, False), PatchApplier(1)
        with torch.no_grad():
            out = [(apply_patch(pt, pa, patch, x[i:i + 128].to(dev).float() / 255, size, False) * 255).round().byte().cpu()
                   for i in range(0, len(x), 128)]
        sets["patch_untargeted_9pct"] = torch.cat(out)
    return sets


@torch.no_grad()
def predict(model, imgs_u8, filt, dev, pool, bs=128):
    preds = []
    for i in range(0, len(imgs_u8), bs):
        b = imgs_u8[i:i + bs]
        if filt is not None:
            hwc = list(b.permute(0, 2, 3, 1).numpy())
            b = torch.from_numpy(np.stack(list(pool.map(filt, hwc)))).permute(0, 3, 1, 2)
        preds.append(classify(model, b.to(dev).float() / 255).argmax(1).cpu())
    return torch.cat(preds)


def main(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = load_model(a.weights, dev)
    x, y = load_split("test", names, size)
    if a.quick:
        idx = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:300]
        x, y = x[idx], y[idx]
    trash = names.index("trash")
    sets = attacked_sets(x, dev, size)
    print(f"{len(x)} test photos; conditions: {list(sets)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    pool = ThreadPoolExecutor(8)
    for label, fname, params in SETTINGS:
        if a.only and not any(o.lower() in label.lower() for o in a.only):
            continue
        t0 = time.time()
        filt = make_filter(fname, params)
        row = {"filter": label}
        for cond, imgs in sets.items():
            pred = predict(model, imgs, filt, dev, pool)
            row[f"{cond} acc"] = (pred == y).float().mean().item()
            if cond.startswith("to_trash"):
                nt = y != trash
                row[f"{cond} ->trash"] = (pred[nt] == trash).float().mean().item()
        rows.append(row)
        print(f"{label:24s} " + "  ".join(f"{k.replace(' acc', '')} {v:.1%}" for k, v in row.items() if k != "filter")
              + f"  ({time.time() - t0:.0f}s)", flush=True)
    keys = list(rows[0])
    with open(OUT / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)
    md = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    md += ["| " + " | ".join([r["filter"]] + [f"{r[k]:.1%}" for k in keys[1:]]) + " |" for r in rows]
    (OUT / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--quick", action="store_true", help="300 random test photos instead of all")
    ap.add_argument("--only", nargs="*", help="only settings whose label contains one of these words")
    main(ap.parse_args())
