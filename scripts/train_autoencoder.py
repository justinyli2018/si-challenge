"""Train the denoising encoder/decoder used by the "Encoder/decoder" input filter (defenses.py).

The autoencoder learns to rebuild clean training photos (model view, 320x320) from copies with random
*generic* noise added: Gaussian, uniform, and random-sign +-eps noise of random strength. It never sees
the adversarial noises or patches, so its effect on them in the GUI is an honest test.
(MagNet's "reformer", Meng & Chen 2017, uses the same idea.)

Usage:
  python scripts/train_autoencoder.py                      # -> runs/autoencoder/ae.pt, log.csv, examples.jpg
  python scripts/train_autoencoder.py --epochs 20 --code 16
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adv_patch import DATA, ROOT, load_split  # noqa: E402

sys.path.insert(0, str(ROOT))
from defenses import DenoisingAE  # noqa: E402

OUT = ROOT / "runs" / "autoencoder"


def add_random_noise(x):
    """Per image, one of: Gaussian (sigma up to 0.08), uniform (up to +-0.08), random sign (+-up to 16/255)."""
    b = x.size(0)
    kind = torch.randint(0, 3, (b, 1, 1, 1), device=x.device)
    s = torch.rand(b, 1, 1, 1, device=x.device)
    gauss = torch.randn_like(x) * s * 0.08
    unif = (torch.rand_like(x) * 2 - 1) * s * 0.08
    sign = (torch.randint_like(x, 0, 2) * 2 - 1) * s * 16 / 255
    n = torch.where(kind == 0, gauss, torch.where(kind == 1, unif, sign))
    return ((x + n) * 255).round().clamp(0, 255) / 255  # 8-bit, like a saved image


def main(a):
    torch.manual_seed(0)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    names = sorted(p.name for p in (DATA / "train").iterdir() if p.is_dir())
    t0 = time.time()
    xtr, _ = load_split("train", names, a.imgsz)
    xva, _ = load_split("val", names, a.imgsz)
    print(f"loaded {len(xtr)} train / {len(xva)} val images in {time.time() - t0:.0f}s", flush=True)

    ae = DenoisingAE(a.code).to(dev)
    print(f"{sum(p.numel() for p in ae.parameters()) / 1e3:.0f}k parameters", flush=True)
    opt = torch.optim.Adam(ae.parameters(), lr=a.lr)
    steps = a.epochs * (len(xtr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    log = open(OUT / "log.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["epoch", "train_loss", "val_mse_clean_in", "val_mse_noisy_in", "val_psnr_noisy_in"])
    best = float("inf")
    for ep in range(1, a.epochs + 1):
        ae.train()
        perm = torch.randperm(len(xtr))
        tot, nb = 0.0, 0
        for i in range(0, len(perm) - a.batch + 1, a.batch):
            x = xtr[perm[i:i + a.batch]].to(dev, non_blocking=True).float() / 255
            # random crop + flips: more variety per epoch, and faster than full 320x320
            c = a.crop
            y0, x0 = np.random.randint(0, a.imgsz - c + 1, 2)
            x = x[:, :, y0:y0 + c, x0:x0 + c]
            if np.random.rand() < 0.5:
                x = x.flip(3)
            with torch.autocast(dev.type, enabled=dev.type == "cuda"):
                rec = ae(add_random_noise(x))
                loss = F.mse_loss(rec.float(), x) + 0.5 * F.l1_loss(rec.float(), x)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot, nb = tot + loss.item(), nb + 1
        ae.eval()
        mse_c = mse_n = 0.0
        with torch.no_grad():
            for i in range(0, len(xva), 64):
                x = xva[i:i + 64].to(dev).float() / 255
                torch.manual_seed(1000 + i)
                mse_c += F.mse_loss(ae(x), x, reduction="sum").item()
                mse_n += F.mse_loss(ae(add_random_noise(x)), x, reduction="sum").item()
        n = xva[:, :, :, :].numel()
        mse_c, mse_n = mse_c / n, mse_n / n
        psnr = 10 * np.log10(1 / mse_n)
        w.writerow([ep, f"{tot / nb:.5f}", f"{mse_c:.6f}", f"{mse_n:.6f}", f"{psnr:.2f}"])
        log.flush()
        print(f"epoch {ep}/{a.epochs} loss {tot / nb:.4f}  val mse clean-in {mse_c:.5f} noisy-in {mse_n:.5f} "
              f"(PSNR {psnr:.1f} dB)  {time.time() - t0:.0f}s", flush=True)
        if mse_n < best:
            best = mse_n
            torch.save({"model": ae.state_dict(), "code": a.code, "imgsz": a.imgsz, "epoch": ep}, OUT / "ae.pt")

    # examples: clean | noisy | reconstruction, for 6 val photos
    ae.load_state_dict(torch.load(OUT / "ae.pt", map_location=dev)["model"])
    idx = torch.linspace(0, len(xva) - 1, 6).long()
    x = xva[idx].to(dev).float() / 255
    torch.manual_seed(3)
    xn = add_random_noise(x)
    with torch.no_grad():
        rec = ae(xn)
    rows = [torch.cat(list(t), 2) for t in (x, xn, rec)]
    grid = (torch.cat(rows, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    cv2.imwrite(str(OUT / "examples.jpg"), grid[..., ::-1])
    print(f"saved {OUT / 'ae.pt'} (rows: clean / noisy / rebuilt in examples.jpg)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgsz", type=int, default=320)
    ap.add_argument("--code", type=int, default=16, help="bottleneck channels (at 1/4 resolution)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=160)
    ap.add_argument("--lr", type=float, default=2e-3)
    main(ap.parse_args())
