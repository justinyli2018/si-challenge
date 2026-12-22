"""Input-processing "defenses": transforms applied to an image before the classifier sees it.

Each filter is a plain function  uint8 RGB HxWx3 image, **params  ->  uint8 RGB HxWx3 image,
registered in FILTERS together with its adjustable parameters, so the GUI (app.py) and the
evaluation script (scripts/defense_eval.py) build their sliders / sweeps from the same table.

All filters run on the square the model actually looks at (centre crop resized to the model's
input size, e.g. 320x320), so a parameter means the same thing for every uploaded photo.

The encoder/decoder filter needs runs/autoencoder/ae.pt, trained by scripts/train_autoencoder.py.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
AE_WEIGHTS = ROOT / "runs" / "autoencoder" / "ae.pt"


def model_view(img_rgb, size):
    """Centre square resized to size x size: what YOLOv5's classify_transforms feeds the network."""
    h, w = img_rgb.shape[:2]
    m = min(h, w)
    top, left = (h - m) // 2, (w - m) // 2
    sq = img_rgb[top:top + m, left:left + m]
    return sq if m == size else cv2.resize(sq, (size, size), interpolation=cv2.INTER_LINEAR)


# ----------------------------------------------------------------------------- filters
def bit_depth(img, bits=4):
    """Feature squeezing (Xu et al. 2018): keep only `bits` bits per colour value."""
    levels = 2 ** int(bits) - 1
    return (np.round(img.astype(np.float32) / 255 * levels) / levels * 255).round().astype(np.uint8)


def compress(img, fmt="JPEG", quality=75):
    """Lossy encode + decode (JPEG or WebP) at the given quality (1 = worst, 100 = best)."""
    ext, flag = (".jpg", cv2.IMWRITE_JPEG_QUALITY) if fmt == "JPEG" else (".webp", cv2.IMWRITE_WEBP_QUALITY)
    ok, buf = cv2.imencode(ext, np.ascontiguousarray(img[..., ::-1]), [flag, int(quality)])
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1])


def rescale(img, scale=0.5):
    """Shrink to `scale` of the size (area averaging), then enlarge back (bilinear)."""
    h, w = img.shape[:2]
    s = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(cv2.resize(img, s, interpolation=cv2.INTER_AREA), (w, h), interpolation=cv2.INTER_LINEAR)


def freq_filter(img, kind="Gaussian", cutoff=0.3, order=2, band="Low-pass"):
    """Filter in the 2-D Fourier domain. cutoff = radius as a fraction of the highest frequency (Nyquist).
    Low-pass keeps the coarse structure and removes fine detail (where adversarial noise mostly lives);
    high-pass keeps only the detail (shown on a grey background), to see what low-pass throws away."""
    h, w = img.shape[:2]
    fy = np.fft.fftfreq(h)[:, None] / 0.5
    fx = np.fft.fftfreq(w)[None, :] / 0.5
    r = np.sqrt(fx ** 2 + fy ** 2) / max(float(cutoff), 1e-3)  # 1 at the cutoff radius
    if kind == "Ideal":
        H = (r <= 1).astype(np.float32)
    elif kind == "Butterworth":
        H = 1 / (1 + r ** (2 * int(order)))
    else:  # Gaussian: 1/sqrt(e) at the cutoff
        H = np.exp(-0.5 * r ** 2)
    if band == "High-pass":
        H = 1 - H
    x = img.astype(np.float32)
    out = np.real(np.fft.ifft2(np.fft.fft2(x, axes=(0, 1)) * H[..., None], axes=(0, 1)))
    if band == "High-pass":
        out += 128
    return np.clip(out, 0, 255).round().astype(np.uint8)


def gaussian_blur(img, sigma=1.0):
    return cv2.GaussianBlur(img, (0, 0), float(sigma))


def median(img, kernel=3):
    return cv2.medianBlur(img, int(kernel) | 1)


def box(img, kernel=3):
    return cv2.blur(img, (int(kernel), int(kernel)))


def bilateral(img, diameter=7, sigma_color=50, sigma_space=5):
    """Edge-preserving smoothing: averages neighbours only if their colour is within ~sigma_color."""
    return cv2.bilateralFilter(img, int(diameter), float(sigma_color), float(sigma_space))


def nl_means(img, h=10):
    """Non-local means denoising (patches 7x7, search window 21x21); h = strength."""
    return cv2.fastNlMeansDenoisingColored(img, None, float(h), float(h), 7, 21)


class DenoisingAE(nn.Module):
    """Small fully-convolutional encoder/decoder. The code is 16 channels at 1/4 resolution (1/3 of the
    input values), so it cannot copy the image exactly and has to keep the content and drop the noise."""

    def __init__(self, code=16):
        super().__init__()
        act = nn.ReLU(inplace=True)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, 1, 1), act, nn.Conv2d(32, 32, 3, 2, 1), act,
            nn.Conv2d(32, 64, 3, 1, 1), act, nn.Conv2d(64, 64, 3, 2, 1), act,
            nn.Conv2d(64, code, 3, 1, 1),
        )
        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(code, 64, 3, 1, 1), act,
            nn.Conv2d(64, 64, 3, 1, 1), act,
            nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(64, 32, 3, 1, 1), act,
            nn.Conv2d(32, 3, 3, 1, 1), nn.Sigmoid(),
        )

    def forward(self, x):  # x: [B,3,H,W] in [0,1], H and W multiples of 4
        return self.decoder(self.encoder(x))


_AE = {}


def load_ae(path=AE_WEIGHTS, device=None):
    key = str(path)
    if key not in _AE:
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found: train it with scripts/train_autoencoder.py")
        device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location=device)
        ae = DenoisingAE(ck.get("code", 16)).to(device).eval()
        ae.load_state_dict(ck["model"])
        _AE[key] = ae
    return _AE[key]


@torch.no_grad()
def autoencoder(img, blend=1.0, passes=1):
    """Encode + decode with the trained denoising autoencoder (MagNet-style "reformer", Meng & Chen 2017).
    blend: 0 = original image, 1 = the reconstruction only. passes: run it through the autoencoder n times."""
    ae = load_ae()
    dev = next(ae.parameters()).device
    h, w = img.shape[:2]
    ph, pw = (-h) % 4, (-w) % 4
    x0 = torch.from_numpy(np.pad(img, ((0, ph), (0, pw), (0, 0)), mode="reflect")).to(dev)
    x0 = x0.permute(2, 0, 1)[None].float() / 255
    x = x0
    for _ in range(int(passes)):
        x = ae(x)
    x = float(blend) * x + (1 - float(blend)) * x0
    return (x[0, :, :h, :w].permute(1, 2, 0) * 255).round().clamp(0, 255).byte().cpu().numpy()


# ----------------------------------------------------------------------------- registry
@dataclass
class Param:
    key: str
    label: str
    default: object
    lo: float = None  # slider range; choices instead for a dropdown
    hi: float = None
    step: float = None
    choices: list = None


@dataclass
class Filter:
    fn: callable
    help: str
    params: list = field(default_factory=list)
    sweep: str = None  # the parameter the GUI's sweep plot varies

    def __call__(self, img, **kw):
        return self.fn(img, **kw)

    def sweep_values(self, n=12):
        p = next(p for p in self.params if p.key == self.sweep)
        k = int(round((p.hi - p.lo) / p.step))  # number of slider steps
        idx = np.arange(k + 1) if k < 16 else np.unique(np.round(np.linspace(0, k, n)))
        return [type(p.default)(round(p.lo + i * p.step, 4)) for i in idx]  # values on the slider's grid


FILTERS = {  # applied in this order when several are switched on
    "Bit-depth reduction (feature squeezing)": Filter(
        bit_depth, "Rounds every colour value to 2^bits levels; tiny noise disappears into the rounding.",
        [Param("bits", "Bits per colour channel", 4, 1, 8, 1)], "bits"),
    "Image compression (JPEG / WebP)": Filter(
        compress, "Lossy encode + decode, as when a photo is saved or sent through a messaging app.",
        [Param("fmt", "Format", "JPEG", choices=["JPEG", "WebP"]),
         Param("quality", "Quality (lower = stronger compression)", 75, 1, 100, 1)], "quality"),
    "Resolution reduction (shrink + enlarge)": Filter(
        rescale, "Shrinks the image and enlarges it back, averaging neighbouring pixels together.",
        [Param("scale", "Scale", 0.5, 0.1, 1.0, 0.05)], "scale"),
    "Frequency-domain filter (FFT)": Filter(
        freq_filter, "Fourier transform, multiply by a filter mask, inverse transform. Cutoff is relative to the "
        "highest frequency. Butterworth order sets how sharp the edge of the mask is.",
        [Param("band", "Band", "Low-pass", choices=["Low-pass", "High-pass"]),
         Param("kind", "Filter shape", "Gaussian", choices=["Gaussian", "Butterworth", "Ideal"]),
         Param("cutoff", "Cutoff frequency (fraction of max)", 0.3, 0.02, 1.0, 0.02),
         Param("order", "Butterworth order", 2, 1, 10, 1)], "cutoff"),
    "Gaussian blur": Filter(
        gaussian_blur, "Weighted average of neighbouring pixels; sigma is the blur radius in pixels.",
        [Param("sigma", "Sigma (pixels)", 1.0, 0.1, 5.0, 0.1)], "sigma"),
    "Spatial smoothing: median filter": Filter(
        median, "Each pixel becomes the median of its kernel x kernel neighbourhood (removes speckles, keeps edges).",
        [Param("kernel", "Kernel size", 3, 3, 15, 2)], "kernel"),
    "Spatial smoothing: mean (box) filter": Filter(
        box, "Each pixel becomes the plain average of its kernel x kernel neighbourhood.",
        [Param("kernel", "Kernel size", 3, 2, 15, 1)], "kernel"),
    "Spatial smoothing: bilateral filter": Filter(
        bilateral, "Edge-preserving: averages only neighbours of a similar colour.",
        [Param("diameter", "Diameter (pixels)", 7, 3, 15, 2),
         Param("sigma_color", "Colour sigma", 50, 5, 150, 5),
         Param("sigma_space", "Space sigma", 5, 1, 20, 1)], "sigma_color"),
    "Spatial smoothing: non-local means": Filter(
        nl_means, "Denoises by averaging similar-looking patches from the whole neighbourhood. Slower (~0.1 s).",
        [Param("h", "Strength h", 10, 1, 30, 1)], "h"),
    "Encoder/decoder (denoising autoencoder)": Filter(
        autoencoder, "A small neural network trained here to rebuild clean photos from noisy ones "
        "(generic Gaussian/uniform noise only, never the adversarial attacks).",
        [Param("blend", "Blend (0 = original, 1 = reconstruction)", 1.0, 0.0, 1.0, 0.05),
         Param("passes", "Passes through the autoencoder", 1, 1, 3, 1)], "blend"),
}


def apply_all(img, settings):
    """settings: [(filter name, {param: value}), ...] for the filters that are switched on, in FILTERS order."""
    order = list(FILTERS)
    for name, kw in sorted(settings, key=lambda s: order.index(s[0])):
        img = FILTERS[name](img, **kw)
    return img
