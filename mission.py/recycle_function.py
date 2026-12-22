import sys
import torch
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

def _find(*candidates):
    """the first of these paths that exists (so the same file works on
    Windows and Linux, and wherever the project folder was copied)"""
    for c in candidates:
        if c and Path(c).exists():
            return Path(c)
    raise FileNotFoundError(
        "none of these files exist:\n  " + "\n  ".join(str(c) for c in candidates if c)
    )


# the YOLOv5 code: next to this file, or in the project folder one level up
YOLOV5_DIR = _find(BASE_DIR / "yolov5", BASE_DIR.parent / "yolov5")
if str(YOLOV5_DIR) not in sys.path:
    sys.path.insert(0, str(YOLOV5_DIR))

# the trained garbage model: models/material_model.pt, or the project's run folder
TRAINED_MODEL = _find(
    MODELS_DIR / "material_model.pt",
    BASE_DIR.parent / "runs" / "garbage10_m_aug320" / "weights" / "best.pt",
    r"D:\yolov5_web\garbage-full\runs\garbage10_m_aug320\weights\best.pt",
)

# ==============================================================================
# Mission 1 and 2: trained to detect objects
# ==============================================================================
CUSTOM_MODEL_PATH = TRAINED_MODEL
OBJECT_IMGSZ = 320  # must match the --img size this model was trained at (run name: garbage10_m_aug320)
_object_model = None
_OBJECT_IS_CLASSIFIER = None

# ==============================================================================
# Mission 3: trained to identify selected materials (YOLOv5 classifier)
# ==============================================================================
MATERIAL_MODEL_PATH = TRAINED_MODEL
MATERIAL_IMGSZ = 320  # image size the material model was trained at
_material_model = None
_material_transform = None

# ==============================================================================
# Mission 4: CLIP
# ==============================================================================
CLIP_NAME = "openai/clip-vit-base-patch32"
_clip_model = None
_clip_processor = None


def _load_object_model():
    """loaded the first time it is needed, from the local yolov5 folder (no
    download from GitHub, no automatic package updates)"""
    global _object_model, _OBJECT_IS_CLASSIFIER
    if _object_model is None:
        from models.common import AutoShape, DetectMultiBackend

        model = DetectMultiBackend(str(CUSTOM_MODEL_PATH), device=torch.device("cpu"))
        # a DETECTION model is wrapped in AutoShape (the wrapper that accepts a file
        # path); a CLASSIFICATION model needs a ready-made tensor instead
        _OBJECT_IS_CLASSIFIER = type(model.model).__name__ == "ClassificationModel"
        _object_model = model.eval() if _OBJECT_IS_CLASSIFIER else AutoShape(model)
    return _object_model


def _load_material_model():
    global _material_model, _material_transform
    if _material_model is None:
        from models.common import DetectMultiBackend
        from utils.augmentations import classify_transforms
        _material_model = DetectMultiBackend(
            str(MATERIAL_MODEL_PATH), device=torch.device("cpu")
        )
        _material_model.eval()
        _material_transform = classify_transforms(MATERIAL_IMGSZ)
    return _material_model, _material_transform


def _material_names(model):
    names = model.names
    return names if isinstance(names, list) else list(names.values())


def detect_objects(photo):
    """run YOLO on an image. returns (name, confidence) as a list for each identified
    object from highest confidence to lowest"""
    _load_object_model()
    # --- Detection model: AutoShape accepts the file path directly ---
    if not _OBJECT_IS_CLASSIFIER:
        results = _object_model(str(photo))
        found = []
        for det in results.pred[0]:
            confidence = round(float(det[4]) * 100)
            cls_id = int(det[5])
            name = _object_model.names[cls_id]
            found.append((name, confidence))
        found.sort(key=lambda item: item[1], reverse=True)
        return found

    # --- Classification model: build the input tensor ourselves ---
    import cv2
    from utils.augmentations import classify_transforms

    image = cv2.imread(str(photo))  # BGR, which is what the YOLOv5 transforms expect
    if image is None:
        print(f"⚠️ Error: Could not read image at {photo}")
        return []

    x = classify_transforms(OBJECT_IMGSZ)(image).unsqueeze(0).float()
    # THE FIX: the model was loaded onto the GPU, so the image tensor must go there too
    x = x.to(next(_object_model.parameters()).device)

    with torch.no_grad():
        probabilities = torch.softmax(_object_model(x), dim=1)[0]

    names = _object_model.names
    if isinstance(names, dict):
        names = list(names.values())

    found = []
    for name, prob in zip(names, probabilities):
        conf = round(float(prob) * 100)
        if conf > 1:  
            found.append((name, conf))
    found.sort(key=lambda item: item[1], reverse=True)
    return found


def known_objects():
    """returns the list of object types that YOLO can identify"""
    names = _load_object_model().names
    return list(names.values()) if isinstance(names, dict) else list(names)


def detect_material(photo):
    """run retrained-YOLO on an image. returns (material, confidence) as a list for
    each identified material from highest confidence to lowest"""
    import cv2
    model, transform = _load_material_model()
    image = cv2.imread(str(photo))  # BGR, which is what the YOLOv5 transforms expect
    x = transform(image).unsqueeze(0).float()
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)[0]
    found = []
    for name, probability in zip(_material_names(model), probabilities):
        found.append((name, round(float(probability) * 100)))
    found.sort(key=lambda item: item[1], reverse=True)
    return found


def known_materials():
    """returns the list of materails that model can identify"""
    model, _ = _load_material_model()
    return _material_names(model)


def _load_clip():
    global _clip_model, _clip_processor
    if _clip_model is None:
        from transformers import CLIPModel, CLIPProcessor
        _clip_model = CLIPModel.from_pretrained(CLIP_NAME, cache_dir=MODELS_DIR)
        _clip_processor = CLIPProcessor.from_pretrained(CLIP_NAME, cache_dir=MODELS_DIR)
    return _clip_model, _clip_processor


def clip_match(photo, text_list):
    from PIL import Image
    model, processor = _load_clip()
    image = Image.open(photo).convert("RGB")
    prompts = ["a photo of a " + text for text in text_list]
    inputs = processor(text=prompts, images=image, return_tensors="pt", padding=True)
    with torch.no_grad():
        probabilities = model(**inputs).logits_per_image.softmax(dim=1)[0]
    found = []
    for text, probability in zip(text_list, probabilities):
        found.append((text, round(float(probability) * 100)))
    found.sort(key=lambda item: item[1], reverse=True)
    return found
    
# ===================================================================
"""
Helper functions for MISSION 6 (adversarial patch) and MISSION 7
(image preprocessing defenses).

Copy everything below the "COPY FROM HERE" marker line (further down) to the end of the
student's recycle_function.py. They use the material model that is
already there (_load_material_model, _material_names, MATERIAL_IMGSZ),
so nothing else needs to change. Extra libraries: none (torch, numpy
and opencv-python are already needed by the material model).

New functions:
  Mission 6: make_patch, add_patch
  Mission 7: add_noise, gaussian_blur, jpeg_compress, median_filter

All new images are saved as files in the photos folder, so students
can open and look at them, and every function returns the path of
the file it saved, which can be given straight to detect_material.
"""
# ======================== COPY FROM HERE ===========================

PHOTOS_DIR = Path(__file__).parent / "photos"
_IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def _model_view(photo):
    """the part of the photo the material model looks at: the centre
    square, resized to MATERIAL_IMGSZ (the same as classify_transforms).
    returns an RGB uint8 numpy array"""
    import cv2

    image = cv2.imread(str(photo))
    if image is None:
        raise FileNotFoundError("cannot read the image " + str(photo))
    h, w = image.shape[:2]
    m = min(h, w)
    top, left = (h - m) // 2, (w - m) // 2
    image = cv2.resize(
        image[top : top + m, left : left + m],
        (MATERIAL_IMGSZ, MATERIAL_IMGSZ),
        interpolation=cv2.INTER_LINEAR,
    )
    return image[..., ::-1].copy()  # BGR -> RGB


def _save(rgb, name):
    """saves an RGB uint8 numpy array in the photos folder, returns its path"""
    import cv2

    PHOTOS_DIR.mkdir(exist_ok=True)
    path = PHOTOS_DIR / name
    cv2.imwrite(str(path), rgb[..., ::-1])
    return path


def _torch_model():
    """the material model as a plain PyTorch network that we can take gradients of"""
    model, _ = _load_material_model()
    net = model.model.float().eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net, _material_names(model)


def _logits(net, images01):
    """images01: [B,3,S,S] RGB in 0..1 -> model scores (before softmax)"""
    import torch

    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return net((images01 - mean) / std)


def _to_tensor(rgb):
    import torch

    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255


def _to_rgb(tensor):
    return (tensor.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()


# ------------------------------------------------------------------ Mission 6
def make_patch(folder, target, size=0.3, rounds=100):
    """trains an adversarial patch on all photos in 'folder' so that the
    material model says 'target' when the patch is on a photo.
    size: patch side as a fraction of the image side (0.3 = 30 %).
    rounds: how many training rounds (more rounds = stronger, slower).
    saves the patch as photos/patch_<target>.png and returns its path"""
    import torch
    import torch.nn.functional as F

    net, names = _torch_model()
    if target not in names:
        raise ValueError(target + " is not a material the model knows: " + str(names))
    files = sorted(
        p for p in Path(folder).iterdir() if p.suffix.lower() in _IMAGE_TYPES
    )
    if len(files) == 0:
        raise FileNotFoundError("no photos found in " + str(folder))
    photos = torch.stack([_to_tensor(_model_view(p)) for p in files])
    target_id = names.index(target)
    S = MATERIAL_IMGSZ
    P = max(8, round(size * S))
    print("Training a", P, "x", P, "patch on", len(files), "photos, target:", target)

    torch.manual_seed(0)
    patch = torch.full((3, P, P), 0.5, requires_grad=True)  # start from gray
    optimizer = torch.optim.Adam([patch], lr=0.05, amsgrad=True)

    for r in range(1, rounds + 1):
        batch = photos[torch.randperm(len(photos))[:8]].clone()
        if torch.rand(1) < 0.5:
            batch = batch.flip(3)
        for i in range(len(batch)):
            # a slightly different patch every time (size, light, noise), so it
            # keeps working when it is not pasted exactly the same way
            p = F.interpolate(
                patch[None], scale_factor=float(torch.empty(1).uniform_(0.9, 1.1)),
                mode="bilinear", align_corners=False,
            )[0]
            p = (p * float(torch.empty(1).uniform_(0.8, 1.2))
                 + float(torch.empty(1).uniform_(-0.1, 0.1))
                 + 0.03 * torch.randn_like(p)).clamp(0, 1)
            k = p.shape[1]
            top, left = (int(torch.randint(S - k + 1, (1,))) for _ in range(2))
            batch[i, :, top : top + k, left : left + k] = p

        scores = _logits(net, batch)
        smooth = (patch[:, 1:] - patch[:, :-1]).abs().mean() + (
            patch[:, :, 1:] - patch[:, :, :-1]
        ).abs().mean()  # keeps the patch smooth, so it could be printed
        loss = F.cross_entropy(scores, torch.full((len(batch),), target_id)) + 0.5 * smooth
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        patch.data.clamp_(0, 1)

        if r % 10 == 0 or r == rounds:
            fooled = round(float((scores.argmax(1) == target_id).float().mean()) * 100)
            print("  round", r, "of", rounds, "| says", target, "on", fooled, "% of the photos")

    return _save(_to_rgb(patch.detach()), "patch_" + target + ".png")


def add_patch(photo, patch, size=0.3, x=50, y=50):
    """pastes the patch on the photo and saves it as photos/<name>_patched.png.
    size: patch side as a fraction of the image side.
    x, y: where the centre of the patch goes, in % (0 = left/top edge,
    100 = right/bottom edge of the square the model looks at).
    returns the path of the new photo"""
    import cv2

    image = _model_view(photo)
    S = image.shape[0]
    k = max(4, round(size * S))
    p = cv2.imread(str(patch))
    if p is None:
        raise FileNotFoundError("cannot read the patch " + str(patch))
    p = cv2.resize(p, (k, k), interpolation=cv2.INTER_LINEAR)[..., ::-1]
    cx, cy = round(x / 100 * S), round(y / 100 * S)
    left = min(max(cx - k // 2, 0), S - k)
    top = min(max(cy - k // 2, 0), S - k)
    image[top : top + k, left : left + k] = p
    return _save(image, Path(photo).stem + "_patched.png")


# ------------------------------------------------------------------ Mission 7
def add_noise(photo, target, strength=8):
    """adds an almost invisible noise to the photo so the material model
    says 'target'. strength: how much each pixel may change, out of 255.
    saves photos/<name>_noise<strength>.png and returns its path"""
    import torch
    import torch.nn.functional as F

    net, names = _torch_model()
    if target not in names:
        raise ValueError(target + " is not a material the model knows: " + str(names))
    target_id = torch.tensor([names.index(target)])
    clean = _to_tensor(_model_view(photo))[None]
    eps = strength / 255
    torch.manual_seed(0)
    noise = torch.empty_like(clean).uniform_(-eps, eps)
    for _ in range(20):  # 20 small steps, each one makes 'target' more likely
        noise.requires_grad_(True)
        loss = F.cross_entropy(_logits(net, (clean + noise).clamp(0, 1)), target_id)
        (grad,) = torch.autograd.grad(loss, noise)
        noise = (noise.detach() - eps / 4 * grad.sign()).clamp(-eps, eps)
    noisy = _to_rgb((clean + noise).clamp(0, 1)[0])
    return _save(noisy, Path(photo).stem + "_noise" + str(strength) + ".png")


def gaussian_blur(photo, strength=1.0):
    """blurs the photo with a Gaussian filter. strength: the sigma of the
    Gaussian, in pixels (0.5 = a little, 3 = a lot).
    saves photos/<name>_blur<strength>.png and returns its path"""
    import cv2

    image = cv2.GaussianBlur(_model_view(photo), (0, 0), strength)
    return _save(image, Path(photo).stem + "_blur" + str(strength) + ".png")


def jpeg_compress(photo, quality=50):
    """saves the photo as a JPEG with the given quality (1 = worst,
    100 = best). JPEG throws away the fine details people hardly see.
    saves photos/<name>_jpeg<quality>.jpg and returns its path"""
    import cv2

    PHOTOS_DIR.mkdir(exist_ok=True)
    path = PHOTOS_DIR / (Path(photo).stem + "_jpeg" + str(quality) + ".jpg")
    cv2.imwrite(
        str(path), _model_view(photo)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
    )
    return path


def median_filter(photo, size=3):
    """replaces every pixel by the middle value (median) of the size x size
    pixels around it. size must be an odd number (3, 5, 7, ...).
    saves photos/<name>_median<size>.png and returns its path"""
    import cv2

    if size % 2 == 0:
        raise ValueError("size must be an odd number, like 3, 5 or 7")
    image = cv2.medianBlur(_model_view(photo), size)
    return _save(image, Path(photo).stem + "_median" + str(size) + ".png")
