"""Heatmap: which parts of the photo pushed the model towards its answer?

The method is Class Activation Mapping (CAM, Zhou et al. 2016). Just before its answer, the model has
a 10 x 10 grid of features for the photo, and each material has a weight for every feature. Multiplying
the two tells us how much each square of the grid spoke for that material.

A heatmap shows WHERE the model looked, not WHETHER it is right.

Try it:   .venv/bin/python heatmap.py examples/glass.jpg      (saves glass_heatmap.png)
"""
import cv2
import numpy as np
import torch

from defenses import model_view

# Ways to show the heatmap. This only changes the picture: the model always gets the photo in colour.
GRAY_PHOTO = "Heatmap on gray photo"
GRAY_PATCH = "Heatmap, only the patch in gray"
COLOR_PHOTO = "Heatmap on color photo"
NO_HEATMAP = "No heatmap"


@torch.no_grad()
def compute_heat(classifier, photo, material=None):
    """classifier: GarbageClassifier from app.py. photo: RGB image.
    material: which answer to explain (default: the model's own answer).
    Returns (heat, view, scores): heat is 0 to 1 for every pixel of view, the square the model looks at."""
    view = model_view(photo, classifier.imgsz)
    head = classifier.model.model.model[-1]  # the last block: features -> average -> one score per material

    saved = {}
    hook = head.conv.register_forward_hook(lambda module, inputs, output: saved.update(features=output))
    try:
        scores = classifier(view)
    finally:
        hook.remove()

    material = material or max(scores, key=scores.get)
    # minus the average: we want what speaks for this material MORE than for the others
    weights = head.linear.weight
    weights = weights[classifier.names.index(material)] - weights.mean(0)
    heat = torch.einsum("c,chw->hw", weights, saved["features"][0]).clamp(min=0).cpu().numpy()

    heat = cv2.resize(heat, view.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return heat / max(heat.max(), 1e-8), view, scores


def draw_heat(view, heat, strength=0.6):
    """Colours the photo: red = mattered most, blue = a little, no colour = not at all."""
    colors = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    alpha = strength * np.sqrt(heat)[..., None]
    return (view * (1 - alpha) + colors * alpha).astype(np.uint8)


def show_heat(view, heat, display=GRAY_PHOTO, patch_area=None):
    """The picture for one of the display options above. patch_area: True for every pixel of the patch."""
    if display == NO_HEATMAP:
        return view
    gray = cv2.cvtColor(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
    if display == GRAY_PHOTO:
        view = gray
    elif display == GRAY_PATCH and patch_area is not None:
        view = np.where(patch_area[..., None], gray, view)
    return draw_heat(view, heat)


def heat_pictures(classifier, results, display=GRAY_PHOTO):
    """One picture for each image in results: [(name, image, scores)], as made by the GUI. The first is the original."""
    original = results[0][1]
    pictures = []
    for name, image, _ in results:
        heat, view, _ = compute_heat(classifier, image)
        patch_area = (image != original).any(-1) if name.startswith("Attacked") else None  # what the attack changed
        pictures.append(show_heat(view, heat, display, patch_area))
    return pictures


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from app import DEFAULT_WEIGHTS, GarbageClassifier

    path = Path(sys.argv[1])
    heat, view, scores = compute_heat(GarbageClassifier(DEFAULT_WEIGHTS), cv2.imread(str(path))[..., ::-1])
    out = path.stem + "_heatmap.png"
    cv2.imwrite(out, draw_heat(view, heat)[..., ::-1])
    print(f"{max(scores, key=scores.get)} ({max(scores.values()):.0%}), saved {out}")
