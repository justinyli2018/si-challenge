"""Universal adversarial *noise* against the garbage classifier.

Where adv_patch.py trains a visible sticker, this trains a faint full-image noise pattern: one perturbation
`delta` (same size as the model input) that is added to every photo, with every pixel changed by at most
--eps (L-infinity bound, e.g. 8/255). It is the "universal adversarial perturbation" idea of
Moosavi-Dezfooli et al. 2017, optimised here by projected Adam on the training split:
  delta <- clip(delta - Adam step, -eps, eps);  adversarial photo = clip(photo + delta, 0, 1)
with the same objectives as adv_patch.py (untargeted: any wrong class; targeted: force --target).

eval compares, on the held-out test split:
  * random-sign noise of the same strength (+-eps on every pixel: the strongest *random* noise at that bound)
  * the trained universal noises, digital (8-bit PNG) and after JPEG quality 90
  * per-image PGD (an attack optimised separately for each photo, 10 steps), as a strongest-case reference
and writes runs/adv_noise/eval_results.json + examples.jpg.
`samples` writes test photos with the noises added to examples_noise/ (lossless PNG, model input size).

Usage:
  python scripts/adv_noise.py train --mode untargeted --eps 8 --name untargeted_eps8
  python scripts/adv_noise.py train --mode targeted --target trash --eps 16 --name to_trash_eps16
  python scripts/adv_noise.py eval    --noises runs/adv_noise/*/noise.png
  python scripts/adv_noise.py samples --noises runs/adv_noise/*/noise.png
"""
import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from adv_patch import DEFAULT_WEIGHTS, ROOT, attack_loss, classify, load_model, load_split, metrics

OUT = ROOT / "runs" / "adv_noise"


# ----------------------------------------------------------------------------- noise I/O
def save_noise(delta, eps, path):
    """noise.png stores delta exactly on the 8-bit grid: pixel = 128 + round(255 * delta).
    noise_visible.png stretches +-eps to the full 0..255 range so you can see the pattern."""
    d = (delta.detach() * 255).round().clamp(-127, 127).cpu().numpy().transpose(1, 2, 0)[..., ::-1]
    cv2.imwrite(str(path), (d + 128).astype(np.uint8))
    cv2.imwrite(str(path.with_name(path.stem + "_visible.png")), ((d / eps + 1) * 127.5).clip(0, 255).astype(np.uint8))


def read_noise(path, device):
    d = cv2.imread(str(path))[..., ::-1].astype(np.float32) - 128
    return torch.from_numpy(d.copy()).permute(2, 0, 1).div(255).to(device)


def add_noise(imgs_u8, delta):
    """uint8 RGB batch + delta -> the 8-bit image you would save, as float [0,1]."""
    return ((imgs_u8.float() / 255 + delta) * 255).round().clamp(0, 255) / 255


def jpeg90(imgs01):
    u8 = (imgs01 * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    dec = [cv2.imdecode(cv2.imencode(".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])[1], 1)[..., ::-1] for im in u8]
    return torch.from_numpy(np.stack(dec).copy()).permute(0, 3, 1, 2).to(imgs01.device).float() / 255


@torch.no_grad()
def predict(model, x, delta, device, bs=128, jpeg=False):
    preds = []
    for i in range(0, len(x), bs):
        imgs = x[i:i + bs].to(device)
        imgs = add_noise(imgs, delta) if delta is not None else imgs.float() / 255
        preds.append(classify(model, jpeg90(imgs) if jpeg else imgs).argmax(1).cpu())
    return torch.cat(preds)


# ----------------------------------------------------------------------------- train
def train(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = load_model(a.weights, dev)
    target = names.index(a.target) if a.mode == "targeted" else None
    eps = a.eps / 255
    out = OUT / a.name
    out.mkdir(parents=True, exist_ok=True)
    print(f"Model {a.weights} ({size}px); mode={a.mode} target={a.target if target is not None else '-'} eps={a.eps}/255")

    t0 = time.time()
    xtr, ytr = load_split("train", names, size)
    xva, yva = load_split("val", names, size)
    print(f"Loaded {len(xtr)} train / {len(xva)} val images in {time.time() - t0:.0f}s")
    clean_va = predict(model, xva, None, dev)

    delta = torch.zeros((3, size, size), device=dev, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    best, log = -1.0, []
    for ep in range(1, a.epochs + 1):
        perm = torch.randperm(len(xtr))
        tot = n = 0
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            idx = perm[i:i + a.batch]
            imgs, y = xtr[idx].to(dev, non_blocking=True).float() / 255, ytr[idx].to(dev)
            if a.flip:  # random horizontal flips: the noise must work on mirrored photos too
                f = torch.rand(len(imgs), device=dev) < 0.5
                imgs = torch.where(f[:, None, None, None], imgs.flip(3), imgs)
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logits = classify(model, (imgs + delta).clamp(0, 1))
            loss = attack_loss(logits, y, a.mode, target)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            delta.data.clamp_(-eps, eps)  # project back into the L-inf ball
            tot += loss.item()
            n += 1
        sched.step()
        pred = predict(model, xva, delta.detach(), dev)
        m = metrics(pred, yva, clean_va, target)
        score = m["predicted_target"] if target is not None else m["fooled_of_clean_correct"]
        row = {"epoch": ep, "attack_loss": round(tot / n, 4), **{k: round(v, 4) for k, v in m.items()}}
        log.append(row)
        print(json.dumps(row), flush=True)
        if score > best:
            best = score
            save_noise(delta, eps, out / "noise.png")
    with open(out / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    (out / "config.json").write_text(json.dumps({**vars(a), "weights": str(a.weights), "img_size": size,
                                                  "best_val_score": best}, indent=2))
    print(f"Done in {(time.time() - t0) / 60:.1f} min. Best val score {best:.3f}; noise saved to {out / 'noise.png'}")


# ----------------------------------------------------------------------------- eval
def pgd(model, imgs01, y, eps, steps=10):
    """Per-image untargeted PGD (Madry et al.): the strongest-case reference, optimised for each photo."""
    alpha, x = eps / 4, imgs01.clone()
    for _ in range(steps):
        x.requires_grad_(True)
        loss = torch.nn.functional.cross_entropy(classify(model, x), y)
        g, = torch.autograd.grad(loss, x)
        x = (imgs01 + (x.detach() + alpha * g.sign() - imgs01).clamp(-eps, eps)).clamp(0, 1)
    return ((x * 255).round() / 255).detach()


def load_noises(paths, names, dev):
    out = {}
    for p in paths:
        cfg = json.loads((Path(p).parent / "config.json").read_text())
        out[Path(p).parent.name] = (read_noise(p, dev), cfg["eps"],
                                    names.index(cfg["target"]) if cfg["mode"] == "targeted" else None)
    return out


def evaluate(a):
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = load_model(a.weights, dev)
    x, y = load_split("test", names, size)
    clean = predict(model, x, None, dev)
    print(f"Test images: {len(x)}  clean accuracy {(clean == y).float().mean():.4f}")
    noises = load_noises(a.noises, names, dev)
    trash = names.index("trash")
    rows = []

    def report(setting, label, eps, pred, tgt):
        m = metrics(pred, y, clean, tgt if tgt is not None else trash)
        wrong = pred[(clean == y) & (pred != y)]
        top = names[wrong.mode().values.item()] if len(wrong) else "-"
        share = (wrong == names.index(top)).float().mean().item() if len(wrong) else 0.0
        rows.append({"setting": setting, "noise": label, "eps": eps, **m, "top_wrong_class": top, "top_wrong_share": share})
        print(f"{setting:14s} eps={eps:>2}/255 {label:22s} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items())
              + f"  wrong->{top} ({share:.0%})", flush=True)

    g = torch.Generator().manual_seed(0)
    for e in sorted({v[1] for v in noises.values()}):
        rnd = (torch.randint(0, 2, (3, size, size), generator=g).float() * 2 - 1).to(dev) * e / 255
        report("digital", "random sign (control)", e, predict(model, x, rnd, dev), None)
    for label, (delta, e, tgt) in noises.items():
        report("digital", label, e, predict(model, x, delta, dev), tgt)
    for label, (delta, e, tgt) in noises.items():
        report("digital+jpeg90", label, e, predict(model, x, delta, dev, jpeg=True), tgt)
    for e in a.pgd_eps:
        preds = []
        for i in range(0, len(x), 64):
            adv = pgd(model, x[i:i + 64].to(dev).float() / 255, y[i:i + 64].to(dev), e / 255)
            with torch.no_grad():
                preds.append(classify(model, adv).argmax(1).cpu())
        report("per-image", "PGD-10 (reference)", e, torch.cat(preds), None)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "eval_results.json").write_text(json.dumps({"clean_accuracy": (clean == y).float().mean().item(),
                                                       "n_test": len(x), "rows": rows}, indent=2))
    print(f"Saved {OUT / 'eval_results.json'}")


# ----------------------------------------------------------------------------- sample images
@torch.no_grad()
def samples(a):
    """examples/<class>.jpg -> examples_noise/<class>_<noise>.png (+ clean, random control, overview, CSV)."""
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = load_model(a.weights, dev)
    noises = load_noises(a.noises, names, dev)
    out = ROOT / "examples_noise"
    out.mkdir(exist_ok=True)
    eps_ctrl = max(v[1] for v in noises.values())
    g = torch.Generator().manual_seed(0)
    variants = {f"random_eps{eps_ctrl}": (torch.randint(0, 2, (3, size, size), generator=g).float() * 2 - 1).to(dev) * eps_ctrl / 255,
                **{k: v[0] for k, v in noises.items()}}
    rows, tiles = [], []
    for f in sorted((ROOT / "examples").glob("*.jpg")):
        im = cv2.imread(str(f))
        h, w = im.shape[:2]
        m = min(h, w)
        im = cv2.resize(im[(h - m) // 2:(h - m) // 2 + m, (w - m) // 2:(w - m) // 2 + m], (size, size), interpolation=cv2.INTER_AREA)
        base = torch.from_numpy(im[..., ::-1].copy()).permute(2, 0, 1)[None].to(dev)
        row = []
        for label, delta in {"clean": None, **variants}.items():
            img = add_noise(base, delta) if delta is not None else base.float() / 255
            u8 = (img[0] * 255).round().byte().permute(1, 2, 0).cpu().numpy()[..., ::-1]
            name = f"{f.stem}_{label}.png"
            cv2.imwrite(str(out / name), u8)
            # classify the file as written, exactly as the GUI would read it
            re = torch.from_numpy(cv2.imread(str(out / name))[..., ::-1].copy()).permute(2, 0, 1)[None].to(dev).float() / 255
            p = classify(model, re).softmax(1)[0]
            k = p.argmax().item()
            rows.append((name, label, f.stem, names[k], p[k].item()))
            t = cv2.resize(u8, (224, 224)).copy()
            cv2.rectangle(t, (0, 196), (224, 224), (0, 0, 0), -1)
            short = label.replace("untargeted_eps", "untgt e").replace("to_trash_eps", "trash e").replace("random_eps", "rand e")
            cv2.putText(t, f"{short}: {names[k]} {p[k]:.0%}", (3, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (80, 220, 80) if names[k] == f.stem else (60, 60, 255), 1, cv2.LINE_AA)
            row.append(t)
        tiles.append(np.hstack(row))
    cv2.imwrite(str(out / "_overview.jpg"), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 90])
    for label, (delta, e, _) in noises.items():  # the noise patterns themselves, stretched to be visible
        d = delta.cpu().numpy().transpose(1, 2, 0)[..., ::-1] * 255
        cv2.imwrite(str(out / f"_noise_{label}_visible.png"), ((d / e + 1) * 127.5).clip(0, 255).astype(np.uint8))
    with open(out / "_predictions.csv", "w") as fh:
        fh.write("file,noise,true_class,predicted,confidence\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]},{r[4]:.3f}\n")
            print(*r[:4], f"{r[4]:.2f}")
    print(f"Saved {len(rows)} images to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--mode", choices=["untargeted", "targeted"], default="untargeted")
    t.add_argument("--target", default="trash", help="class to force (targeted mode)")
    t.add_argument("--eps", type=int, default=8, help="max change per pixel, in 0..255 units")
    t.add_argument("--name", required=True)
    t.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=0.002)
    t.add_argument("--no-flip", dest="flip", action="store_false")
    for name in ("eval", "samples"):
        e = sub.add_parser(name)
        e.add_argument("--noises", nargs="+", required=True)
        e.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
        e.add_argument("--pgd-eps", type=int, nargs="+", default=[4, 8])
    a = ap.parse_args()
    {"train": train, "eval": evaluate, "samples": samples}[a.cmd](a)
