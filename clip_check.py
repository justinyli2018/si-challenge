"""CLIP second opinion for the YOLOv5 garbage classifier.

CLIP (OpenAI, 2021) matches images against text. It was never trained on this project's data: it classifies
"zero-shot" by comparing the photo with a few text descriptions of every class (PROMPTS below) and picking
the closest. That makes it an *independent* check: when CLIP and YOLOv5 agree the answer is much more
likely to be right, and a disagreement flags photos worth a second look (including adversarially attacked ones,
since attacks trained against YOLOv5 do not target CLIP).

The CLIP weights are downloaded from Hugging Face on first use into clip_models/ next to this file.

Measure how useful the check is on the held-out test split:
  python clip_check.py --split test                       # default CLIP model
  python clip_check.py --split val --clip openai/clip-vit-base-patch32
"""
import argparse
import site
import sys
from pathlib import Path

import numpy as np
import torch

# transformers imports torchaudio whenever it can find one. Ignore packages in the user's ~/.local, which
# may hold a torchaudio built for another PyTorch (it crashes on import); everything needed is in the env.
sys.path[:] = [p for p in sys.path if not p.startswith(site.getuserbase())]

ROOT = Path(__file__).resolve().parent
DEFAULT_CLIP = "openai/clip-vit-large-patch14"
CACHE = ROOT / "clip_models"

# Several descriptions per class, averaged (prompt ensembling, as in the CLIP paper).
# Written from what the training data contains, e.g. "cardboard" includes drink cartons and "trash" is mostly
# litter, masks, toothbrushes and nappies; tuned on the val split only.
PROMPTS = {
    "battery": ["a battery", "AA batteries", "a car battery", "a phone or laptop battery pack"],
    "biological": ["food", "fruit", "vegetables", "bread", "food waste"],
    "cardboard": ["a cardboard box", "flattened cardboard", "a juice or milk carton", "cardboard packaging"],
    "clothes": ["a piece of clothing", "a shirt", "trousers or jeans", "a jacket"],
    "glass": ["a glass bottle", "a glass jar", "glassware"],
    "metal": ["a metal can", "an aluminium drink can", "a tin can", "a metal container"],
    "paper": ["paper", "a newspaper", "a magazine", "crumpled paper", "a sheet of paper", "paper documents",
              "a paper towel or tissue", "toilet paper rolls"],
    "plastic": ["a plastic bottle", "a plastic container", "a plastic bag", "plastic packaging",
                "plastic water bottles", "a plastic jug", "a crushed plastic bottle"],
    "shoes": ["a pair of shoes", "a shoe", "sneakers", "boots or sandals"],
    "trash": ["litter on the ground", "a cigarette butt", "a candy wrapper", "a face mask", "a toothbrush",
              "a diaper", "general waste"],
}
TEMPLATE = "a photo of {}."


def _features(out):
    """transformers 4 returns the projected embedding tensor; transformers 5 wraps it in .pooler_output."""
    return getattr(out, "pooler_output", out).float()


class ClipValidator:
    def __init__(self, classes, model_name=DEFAULT_CLIP, device=None):
        from transformers import CLIPModel, CLIPProcessor  # imported lazily: only needed when CLIP is switched on

        missing = [c for c in classes if c not in PROMPTS]
        if missing:
            raise ValueError(f"no CLIP prompts for classes {missing}; add them to PROMPTS in clip_check.py")
        self.classes = list(classes)
        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model = CLIPModel.from_pretrained(model_name, cache_dir=CACHE, torch_dtype=dtype).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name, cache_dir=CACHE)
        with torch.no_grad():
            emb = []
            for c in self.classes:
                t = self.proc(text=[TEMPLATE.format(p) for p in PROMPTS[c]], return_tensors="pt", padding=True).to(self.device)
                e = torch.nn.functional.normalize(_features(self.model.get_text_features(**t)), dim=-1).mean(0)
                emb.append(torch.nn.functional.normalize(e, dim=0))
            self.text = torch.stack(emb)  # [classes, dim]
        self.scale = self.model.logit_scale.exp().float().item()

    @torch.no_grad()
    def probs(self, images_rgb):
        """List of HxWx3 uint8 RGB arrays -> [N, classes] probabilities."""
        x = self.proc(images=list(images_rgb), return_tensors="pt")["pixel_values"].to(self.device, self.model.dtype)
        img = torch.nn.functional.normalize(_features(self.model.get_image_features(pixel_values=x)), dim=-1)
        return (self.scale * img @ self.text.T).softmax(-1).cpu().numpy()

    def __call__(self, image_rgb):
        """One image -> {class: probability}, same format as GarbageClassifier."""
        return dict(zip(self.classes, map(float, self.probs([image_rgb])[0])))


def verdict(yolo_top, clip_scores):
    """Markdown line comparing the two models."""
    top = max(clip_scores, key=clip_scores.get)
    if top == yolo_top:
        return f"✅ **CLIP agrees**: {top} ({clip_scores[top]:.0%})."
    return (f"⚠️ **CLIP disagrees**: CLIP thinks **{top}** ({clip_scores[top]:.0%}); "
            f"it gives *{yolo_top}* {clip_scores.get(yolo_top, 0):.0%}. Double-check this photo.")


# ----------------------------------------------------------------------------- evaluation on a split
def evaluate(a):
    import cv2

    from app import DEFAULT_WEIGHTS, GarbageClassifier

    yolo = GarbageClassifier(a.weights)
    clip = ClipValidator(yolo.names, a.clip)
    files = [(p, c) for c in yolo.names for p in sorted((ROOT / "datasets" / "garbage10" / a.split / c).glob("*.jpg"))]
    y, yp, cp = [], [], []
    for i in range(0, len(files), 64):
        ims = [cv2.imread(str(p))[..., ::-1].copy() for p, _ in files[i:i + 64]]
        cp += list(clip.probs(ims).argmax(1))
        yp += [yolo.names.index(max(s, key=s.get)) for s in map(yolo, ims)]
        y += [yolo.names.index(c) for _, c in files[i:i + 64]]
    y, yp, cp = map(np.array, (y, yp, cp))
    agree = yp == cp
    print(f"{a.split}: {len(y)} images   CLIP model {a.clip}")
    print(f"  YOLOv5 accuracy             {np.mean(yp == y):.1%}")
    print(f"  CLIP zero-shot accuracy     {np.mean(cp == y):.1%}")
    print(f"  agree                       {agree.mean():.1%} of photos; YOLOv5 right on {np.mean(yp[agree] == y[agree]):.1%} of those")
    print(f"  disagree                    {(~agree).mean():.1%} of photos; YOLOv5 right on {np.mean(yp[~agree] == y[~agree]):.1%}, "
          f"CLIP right on {np.mean(cp[~agree] == y[~agree]):.1%} of those")
    wrong = yp != y
    print(f"  YOLOv5 mistakes flagged     {np.mean(~agree[wrong]):.1%} ({np.sum(~agree & wrong)} of {wrong.sum()})")
    print("  CLIP per-class recall      " + "  ".join(f"{c} {np.mean(cp[y == k] == k):.0%}" for k, c in enumerate(yolo.names)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--clip", default=DEFAULT_CLIP)
    ap.add_argument("--weights", default=str(ROOT / "runs" / "garbage10_m_aug320" / "weights" / "best.pt"))
    evaluate(ap.parse_args())
