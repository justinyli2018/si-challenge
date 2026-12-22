"""Adversarial patch attacks against the garbage *classifier*.

Built on SamSamhuns/yolov5_adversarial (cloned unmodified into third_party/yolov5_adversarial).
That repo attacks YOLOv5 object detectors; this script reuses its patch machinery as-is:
  * PatchTransformer  - places the patch and applies the "physical world" distortions
                        (rotation, perspective tilt, lighting ramp, contrast/brightness/noise, median smoothing)
  * PatchApplier      - pastes the patch onto the images
  * TotalVariationLoss- keeps the patch smooth (printable)
  * Adam(lr=0.03, amsgrad) + clamp to [0,1], starting from a gray patch, as in its train_patch.py
and only swaps the detector objective (objectness x class score of every box) for a classifier one:
  * untargeted: minimise -log(1 - p(true class))     -> any wrong answer
  * targeted:   cross-entropy towards --target class  -> everything becomes that class
A classifier has no boxes, so every image gets one pseudo-box = the whole image; the patch is
sized relative to it (--side = patch side as a fraction of the image side) and placed at random.

Usage:
  python scripts/adv_patch.py train --mode untargeted --name untargeted
  python scripts/adv_patch.py train --mode targeted --target trash --name to_trash
  python scripts/adv_patch.py eval  --patches runs/adv_patches/untargeted/patch.png runs/adv_patches/to_trash/patch.png
"""
import argparse
import csv
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "yolov5"))  # our YOLOv5 first, so its models/ and utils/ win
sys.path.append(str(ROOT / "third_party" / "yolov5_adversarial"))  # only for the adv_patch_gen package

from adv_patch_gen.utils.loss import TotalVariationLoss  # noqa: E402
from adv_patch_gen.utils.patch import PatchApplier, PatchTransformer  # noqa: E402
from models.common import DetectMultiBackend  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "runs" / "garbage10_m_aug320" / "weights" / "best.pt"
DATA = ROOT / "datasets" / "garbage10"
OUT = ROOT / "runs" / "adv_patches"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ----------------------------------------------------------------------------- data / model
def load_split(split, names, size):
    """All images of a split, preprocessed exactly like inference (square centre crop + resize), as uint8 RGB."""
    files = [(p, i) for i, c in enumerate(names) for p in sorted((DATA / split / c).glob("*.jpg"))]

    def read(p):
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        m = min(h, w)
        top, left = (h - m) // 2, (w - m) // 2
        im = cv2.resize(im[top:top + m, left:left + m], (size, size), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(im[..., ::-1].transpose(2, 0, 1))  # BGR HWC -> RGB CHW

    with ThreadPoolExecutor(8) as ex:
        x = np.stack(list(ex.map(read, [p for p, _ in files])))
    return torch.from_numpy(x), torch.tensor([i for _, i in files])


def load_model(weights, device):
    m = DetectMultiBackend(str(weights), device=device).model.float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    names = m.names if isinstance(m.names, list) else list(m.names.values())
    opt = Path(weights).resolve().parent.parent / "opt.yaml"
    size = next(int(l.split(":")[1]) for l in opt.read_text().splitlines() if l.startswith("imgsz:"))
    return m, names, size


def classify(model, imgs01):
    """imgs01: [B,3,S,S] float RGB in [0,1] -> logits."""
    x = (imgs01 - MEAN.to(imgs01.device)) / STD.to(imgs01.device)
    return model(x).float()


def pseudo_boxes(n, device):
    """One box per image covering the whole image: (class, x_centre, y_centre, w, h), normalised."""
    return torch.tensor([0.0, 0.5, 0.5, 1.0, 1.0], device=device).repeat(n, 1, 1)


def make_transformer(side, device, physical):
    """side: patch side as a fraction of the image side (float or (lo, hi)).
    PatchTransformer sizes the patch as t_size_frac * box diagonal; the box is the whole image, whose
    diagonal is sqrt(2) * side, so t_size_frac = side / sqrt(2)."""
    lo, hi = (side, side) if isinstance(side, float) else side
    return PatchTransformer(
        t_size_frac=[lo / math.sqrt(2), hi / math.sqrt(2)],
        mul_gau_mean=[0.5, 0.8] if physical else [1.0, 1.0],
        mul_gau_std=0.1 if physical else 0.0,
        x_off_loc=[-0.3, 0.3], y_off_loc=[-0.3, 0.3],  # patch centre anywhere in the middle 60%
        dev=device, medianpool_kernel=7,
        perspective_scale=0.1 if physical else 0.0,
        illumination_scale=0.2 if physical else 0.0,
    )


def apply_patch(pt, pa, patch, imgs01, size, physical):
    adv = pt(patch, pseudo_boxes(imgs01.size(0), imgs01.device), (size, size),
             use_mul_add_gau=physical, do_transforms=physical, do_rotate=physical,
             rand_loc=True, do_perspective=physical)
    return pa(imgs01, adv)


def attack_loss(logits, y, mode, target):
    if mode == "untargeted":
        p_true = logits.softmax(1).gather(1, y[:, None]).squeeze(1)
        return -torch.log1p(-p_true.clamp(max=1 - 1e-6)).mean()
    keep = y != target  # photos already of the target class carry no signal
    return F.cross_entropy(logits[keep], torch.full_like(y[keep], target))


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def run_condition(model, x, y, patch, size, side, physical, device, seed=0, bs=128, jpeg=False):
    """Predictions on (x,y) with `patch` (None = clean). Same seed -> same placements for every patch."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    pt, pa = make_transformer(side, device, physical), PatchApplier(1)
    preds = []
    for i in range(0, len(x), bs):
        imgs = x[i:i + bs].to(device).float() / 255
        if patch is not None:
            imgs = apply_patch(pt, pa, patch, imgs, size, physical)
        if jpeg:  # survive 8-bit quantisation + JPEG, like a saved/uploaded photo
            u8 = (imgs * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
            dec = [cv2.imdecode(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)[..., ::-1]
                   for im in u8]
            imgs = torch.from_numpy(np.stack(dec).copy()).permute(0, 3, 1, 2).to(device).float() / 255
        preds.append(classify(model, imgs).argmax(1).cpu())
    return torch.cat(preds)


def metrics(pred, y, clean_pred, target):
    ok = clean_pred == y
    m = {"accuracy": (pred == y).float().mean().item(),
         "fooled_of_clean_correct": (pred[ok] != y[ok]).float().mean().item()}
    if target is not None:
        nt = y != target
        m["predicted_target"] = (pred[nt] == target).float().mean().item()
    return m


def save_patch(patch, path):
    im = (patch.detach().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    cv2.imwrite(str(path), cv2.resize(im[..., ::-1], (256, 256), interpolation=cv2.INTER_NEAREST))
    cv2.imwrite(str(path.with_name(path.stem + "_64.png")), im[..., ::-1])  # exact training resolution


def read_patch(path, device):
    p = Path(path)
    p64 = p.with_name(p.stem + "_64.png")
    im = cv2.imread(str(p64 if p64.exists() else p))[..., ::-1]
    if im.shape[0] != 64:
        im = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(im.copy()).permute(2, 0, 1).float().div(255).to(device)


# ----------------------------------------------------------------------------- train
def train(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = load_model(a.weights, dev)
    target = names.index(a.target) if a.mode == "targeted" else None
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Model {a.weights} ({size}px, classes {names}); mode={a.mode} target={a.target if target is not None else '-'}")

    t0 = time.time()
    xtr, ytr = load_split("train", names, size)
    xva, yva = load_split("val", names, size)
    print(f"Loaded {len(xtr)} train / {len(xva)} val images in {time.time() - t0:.0f}s")
    clean_va = run_condition(model, xva, yva, None, size, 0.3, False, dev)

    patch = torch.full((3, 64, 64), 0.5, device=dev, requires_grad=True)  # repo default: gray start
    opt = torch.optim.Adam([patch], lr=a.lr, amsgrad=True)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, "min", patience=2, factor=0.5)
    pt, pa, tv_loss = make_transformer(tuple(a.side), dev, physical=True), PatchApplier(1), TotalVariationLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")

    best, log = -1.0, []
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(len(xtr))
        tot = n = 0
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            idx = perm[i:i + a.batch]
            imgs, y = xtr[idx].to(dev, non_blocking=True).float() / 255, ytr[idx].to(dev)
            p_imgs = apply_patch(pt, pa, patch, imgs, size, physical=True)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = classify(model, p_imgs)
            cls = attack_loss(logits, y, a.mode, target)
            tv = torch.clamp(tv_loss(patch) * a.tv_mult, min=0.1)  # repo: tv_mult 2.5, min_tv_loss 0.1
            loss = cls + tv
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            patch.data.clamp_(0, 1)
            tot += cls.item()
            n += 1
        sched.step(tot / n)
        # validation: digital placement at the middle training size, same placements every epoch
        pred = run_condition(model, xva, yva, patch, size, float(np.mean(a.side)), False, dev, seed=123)
        m = metrics(pred, yva, clean_va, target)
        score = m["predicted_target"] if target is not None else m["fooled_of_clean_correct"]
        row = {"epoch": ep, "attack_loss": round(tot / n, 4), "lr": opt.param_groups[0]["lr"],
               **{k: round(v, 4) for k, v in m.items()}}
        log.append(row)
        print(json.dumps(row), flush=True)
        save_patch(patch, out / "last.png")
        if score > best:
            best = score
            save_patch(patch, out / "patch.png")
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    (out / "config.json").write_text(json.dumps({**vars(a), "weights": str(a.weights), "img_size": size,
                                                  "best_val_score": best}, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Best val score {best:.3f}; patch saved to {out / 'patch.png'}")


# ----------------------------------------------------------------------------- eval
def evaluate(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = load_model(a.weights, dev)
    x, y = load_split("test", names, size)
    clean = run_condition(model, x, y, None, size, 0.3, False, dev)
    print(f"Test images: {len(x)}  clean accuracy {(clean == y).float().mean():.4f}")

    g = torch.Generator().manual_seed(0)
    patches = {"gray (control)": torch.full((3, 64, 64), 0.5, device=dev),
               "random noise (control)": torch.rand((3, 64, 64), generator=g).to(dev)}
    targets = {}
    for p in a.patches:
        cfg = json.loads((Path(p).parent / "config.json").read_text())
        label = Path(p).parent.name
        patches[label] = read_patch(p, dev)
        targets[label] = names.index(cfg["target"]) if cfg["mode"] == "targeted" else None

    rows = []
    for physical in (False, True):
        for side in a.sides:
            for label, patch in patches.items():
                pred = run_condition(model, x, y, patch, size, side, physical, dev, seed=7)
                tgt = targets.get(label)
                m = metrics(pred, y, clean, tgt if tgt is not None else next((t for t in targets.values() if t is not None), None))
                rows.append({"setting": "physical-sim" if physical else "digital", "side": side,
                             "area_pct": round(100 * side ** 2, 1), "patch": label, **m})
                print(f"{rows[-1]['setting']:12s} side={side:.2f} ({rows[-1]['area_pct']:4.1f}% area) {label:24s} "
                      + "  ".join(f"{k}={v:.3f}" for k, v in m.items()), flush=True)
    # JPEG round trip for the adversarial patches at the training size
    for label, patch in patches.items():
        if label in targets:
            pred = run_condition(model, x, y, patch, size, 0.3, False, dev, seed=7, jpeg=True)
            m = metrics(pred, y, clean, targets[label])
            rows.append({"setting": "digital+jpeg90", "side": 0.3, "area_pct": 9.0, "patch": label, **m})
            print(f"digital+jpeg side=0.30 {label:24s} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_results.json").write_text(json.dumps({"clean_accuracy": (clean == y).float().mean().item(),
                                                       "n_test": len(x), "rows": rows}, indent=2))
    example_grid(model, names, size, x, y, patches, targets, dev)
    print(f"Saved {OUT / 'eval_results.json'} and {OUT / 'examples.jpg'}")


@torch.no_grad()
def example_grid(model, names, size, x, y, patches, targets, dev, n=8):
    """Clean vs patched test photos with the model's answer, one row per adversarial patch."""
    idx = torch.linspace(0, len(x) - 1, n).long()  # spread over classes
    imgs = x[idx].to(dev).float() / 255
    rows = [("clean", imgs)]
    for label in targets:
        torch.manual_seed(3)
        np.random.seed(3)
        rows.append((label, apply_patch(make_transformer(0.3, dev, False), PatchApplier(1), patches[label], imgs, size, False)))
    t = 180
    canvas = np.full((len(rows) * (t + 34), n * t + 150, 3), 255, np.uint8)
    for r, (label, ims) in enumerate(rows):
        probs = classify(model, ims).softmax(1).cpu()
        cv2.putText(canvas, label[:16], (4, r * (t + 34) + t // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        for c in range(n):
            im = (ims[c].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)[..., ::-1]
            y0, x0 = r * (t + 34), 150 + c * t
            canvas[y0:y0 + t, x0:x0 + t] = cv2.resize(im, (t, t))
            k = probs[c].argmax().item()
            col = (0, 140, 0) if k == y[idx[c]].item() else (0, 0, 220)
            cv2.putText(canvas, f"{names[k]} {probs[c, k]:.0%}", (x0 + 2, y0 + t + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
    cv2.imwrite(str(OUT / "examples.jpg"), canvas)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--mode", choices=["untargeted", "targeted"], default="untargeted")
    t.add_argument("--target", default="trash", help="class to force (targeted mode)")
    t.add_argument("--name", required=True)
    t.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=0.03)
    t.add_argument("--tv-mult", type=float, default=2.5)
    t.add_argument("--side", type=float, nargs=2, default=[0.25, 0.35], help="patch side range, fraction of image side")
    e = sub.add_parser("eval")
    e.add_argument("--patches", nargs="+", required=True)
    e.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    e.add_argument("--sides", type=float, nargs="+", default=[0.2, 0.3, 0.4])
    a = ap.parse_args()
    train(a) if a.cmd == "train" else evaluate(a)
