"""Check that this folder's Python environment can run the GUI and train attacks.

    .venv/bin/python check_env.py        (Windows: .venv\\Scripts\\python check_env.py)

Prints package versions and whether a GPU is usable, loads the default model, classifies one example photo,
and runs one training step of the adversarial patch code. Ends with "ALL OK" if everything works.
"""
import importlib
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ok = True


def check(name, fn):
    global ok
    try:
        msg = fn()
        print(f"  [ok]   {name}{': ' + msg if msg else ''}")
    except Exception as e:
        ok = False
        print(f"  [FAIL] {name}: {type(e).__name__}: {e}")


print(f"Python {platform.python_version()} on {platform.system()} {platform.machine()}")
print("Packages")
for mod in ["torch", "torchvision", "cv2", "numpy", "pandas", "PIL", "yaml", "matplotlib", "gradio", "ultralytics", "transformers"]:
    check(mod, lambda m=mod: getattr(importlib.import_module(m), "__version__", ""))

import torch  # noqa: E402

print("Hardware")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"  [ok]   NVIDIA GPU: {p.name}, {p.total_memory / 2**30:.1f} GB  -> attack training is fast")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("  [info] Apple GPU (MPS) present, but the training scripts use CUDA or CPU: training runs on the CPU (slow)")
else:
    print("  [info] no CUDA GPU: the GUI works fine, but attack training runs on the CPU (expect hours, not minutes)")

print("Project")
sys.path.insert(0, str(ROOT / "yolov5"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))


def classify_example():
    import cv2
    from app import DEFAULT_WEIGHTS, GarbageClassifier

    clf = GarbageClassifier(DEFAULT_WEIGHTS)
    img = sorted((ROOT / "examples").glob("*.jpg"))[0]
    scores = clf(cv2.imread(str(img))[..., ::-1].copy())
    top = max(scores, key=scores.get)
    return f"{img.name} -> {top} {scores[top]:.0%}"


def patch_step():
    import adv_patch as ap

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, names, size = ap.load_model(ap.DEFAULT_WEIGHTS, dev)
    x = torch.rand(4, 3, size, size, device=dev)
    patch = torch.full((3, 64, 64), 0.5, device=dev, requires_grad=True)
    pt, pa = ap.make_transformer((0.25, 0.35), dev, physical=True), ap.PatchApplier(1)
    t = time.time()
    loss = ap.attack_loss(ap.classify(model, ap.apply_patch(pt, pa, patch, x, size, True)), torch.zeros(4, dtype=torch.long, device=dev), "untargeted", None)
    loss.backward()
    assert patch.grad is not None and torch.isfinite(patch.grad).all()
    return f"gradient OK on {dev} ({time.time() - t:.1f}s for 4 images)"


def dataset():
    d = ROOT / "datasets" / "garbage10"
    n = {s: sum(1 for _ in (d / s).glob("*/*.jpg")) for s in ("train", "val", "test")}
    # the photos are not in the repo: the app runs without them, only training and evaluation need them
    return ", ".join(f"{k} {v or 'not present (optional)'}" for k, v in n.items())


check("dataset", dataset)
check("classify an example photo", classify_example)
check("adversarial patch training step", patch_step)
check("input filters (incl. autoencoder)", lambda: __import__("defenses").autoencoder(__import__("numpy").zeros((64, 64, 3), "uint8")).shape and "")
print("ALL OK" if ok else "SOME CHECKS FAILED (see [FAIL] lines above)")
sys.exit(0 if ok else 1)
