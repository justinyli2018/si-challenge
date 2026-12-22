"""Web GUI for the YOLOv5 garbage classifier.

Run:   ./env/bin/python app.py            (then open http://127.0.0.1:7860)
       ./env/bin/python app.py --weights path/to/best.pt --share
       ./env/bin/python app.py --max-file-size 5mb      (reject larger uploads; default 10mb)
       ./env/bin/python app.py --no-llm                 (hide the LLM second opinion; API keys: llm_check.py)

Every trained model found at runs/<name>/weights/best.pt can be picked from a dropdown
in the page; the one passed with --weights (default: DEFAULT_WEIGHTS) is selected first.
"""
import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import json

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "yolov5"))

from models.common import DetectMultiBackend  # noqa: E402
from utils.augmentations import classify_transforms  # noqa: E402

from defenses import FILTERS, apply_all, model_view  # noqa: E402
from heatmap import COLOR_PHOTO, GRAY_PATCH, GRAY_PHOTO, NO_HEATMAP, heat_pictures  # noqa: E402

DEFAULT_WEIGHTS = ROOT / "runs" / "garbage10_m_aug320" / "weights" / "best.pt"
MODEL_LABELS = {  # friendly names for the dropdown; other runs show their folder name
    "garbage10_m_aug320": "10 classes, YOLOv5m 320px + augmentation (recommended, 94.9% test)",
    "garbage10_m_aug224": "10 classes, YOLOv5m 224px + augmentation (94.4% test)",
    "garbage10_m": "10 classes, YOLOv5m, no augmentation (91.1% test)",
    "garbage10_l": "10 classes, YOLOv5l, no augmentation (90.6% test)",
    "garbage_cls": "6 classes, YOLOv5m, TrashNet only (old, 64% on real photos)",
}

# Which bin each class goes into (a common household convention; local rules differ).
BIN_HINT = {
    "cardboard": "♻️ Recycling (flatten the box)",
    "glass": "♻️ Recycling (glass)",
    "metal": "♻️ Recycling (cans / metal)",
    "paper": "♻️ Recycling (paper)",
    "plastic": "♻️ Recycling (check the resin code)",
    "trash": "🗑️ General waste / landfill",
    "battery": "⚠️ Hazardous: take to a battery drop-off point, never the regular bin",
    "biological": "🌱 Organic / compost (food and garden waste)",
    "clothes": "👕 Textiles: donate if wearable, otherwise textile recycling",
    "shoes": "👟 Textiles: donate if wearable, otherwise textile recycling",
}


def train_imgsz(weights, fallback=224):
    """Image size the model was trained at, read from runs/<name>/opt.yaml (saved by YOLOv5)."""
    opt = Path(weights).resolve().parent.parent / "opt.yaml"
    if opt.exists():
        for line in opt.read_text().splitlines():
            if line.startswith("imgsz:"):
                return int(line.split(":", 1)[1])
    return fallback


class GarbageClassifier:
    def __init__(self, weights, imgsz=None):
        imgsz = imgsz or train_imgsz(weights)
        self.imgsz = imgsz
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = DetectMultiBackend(str(weights), device=self.device)
        self.model.eval()
        self.names = self.model.names if isinstance(self.model.names, list) else list(self.model.names.values())
        self.transform = classify_transforms(imgsz)

    @torch.no_grad()
    def __call__(self, image_rgb: np.ndarray) -> dict:
        bgr = np.ascontiguousarray(image_rgb[..., ::-1])  # YOLOv5 transforms expect BGR (OpenCV order)
        x = self.transform(bgr).unsqueeze(0).to(self.device).float()
        probs = F.softmax(self.model(x), dim=1)[0].cpu().numpy()
        return {self.names[i]: float(p) for i, p in enumerate(probs)}


def find_patches():
    """Adversarial patches trained by scripts/adv_patch.py, as {dropdown label: 64x64 RGB uint8 array}.
    The model always saw the patch after the repo's 7x7 median smoothing, so that smoothed version is
    what gets pasted here (and what you would print)."""
    sys.path.append(str(ROOT / "third_party" / "yolov5_adversarial"))
    from adv_patch_gen.utils.median_pool import MedianPool2d

    found = {}
    for cfg_file in sorted((ROOT / "runs" / "adv_patches").glob("*/config.json")):
        cfg = json.loads(cfg_file.read_text())
        f = cfg_file.parent / "patch_64.png"
        if not f.exists():
            continue
        raw = torch.from_numpy(cv2.imread(str(f))[..., ::-1].copy()).permute(2, 0, 1).float()[None] / 255
        smooth = MedianPool2d(kernel_size=7, same=True)(raw)[0].permute(1, 2, 0).numpy()
        label = "untargeted (any wrong class)" if cfg["mode"] == "untargeted" else f"targeted: make it '{cfg['target']}'"
        if label in found:  # several patches of the same kind: tell them apart by their folder (--name)
            label += f" [{cfg_file.parent.name}]"
        found[label] = (smooth * 255).round().astype(np.uint8)
    return found


def paste_patch(img_rgb, patch_rgb, side, cx, cy):
    """Paste a square patch onto the part of the photo the model sees (its centre square).
    side: patch side as a fraction of that square; cx, cy: patch centre in [0, 1] within it."""
    h, w = img_rgb.shape[:2]
    m = min(h, w)
    top, left = (h - m) // 2, (w - m) // 2
    s = max(2, int(round(side * m)))
    patch = cv2.resize(patch_rgb, (s, s), interpolation=cv2.INTER_LINEAR)
    x0, y0 = int(round(left + cx * m - s / 2)), int(round(top + cy * m - s / 2))
    out = img_rgb.copy()
    xa, ya, xb, yb = max(x0, 0), max(y0, 0), min(x0 + s, w), min(y0 + s, h)
    out[ya:yb, xa:xb] = patch[ya - y0:yb - y0, xa - x0:xb - x0]
    return out


def find_noises():
    """Universal adversarial noises trained by scripts/adv_noise.py (plus same-strength random controls),
    as {dropdown label: int16 HxWx3 RGB delta in 0..255 units, at the model's input size}."""
    found, eps_seen, size = {}, set(), None
    for cfg_file in sorted((ROOT / "runs" / "adv_noise").glob("*/config.json"), key=lambda f: json.loads(f.read_text())["eps"]):
        cfg = json.loads(cfg_file.read_text())
        f = cfg_file.parent / "noise.png"
        if not f.exists():
            continue
        delta = cv2.imread(str(f))[..., ::-1].astype(np.int16) - 128  # stored as 128 + delta
        kind = "untargeted (any wrong class)" if cfg["mode"] == "untargeted" else f"targeted: make it '{cfg['target']}'"
        label = f"noise ±{cfg['eps']}/255: {kind}"
        found[label + (f" [{cfg_file.parent.name}]" if label in found else "")] = delta
        eps_seen.add(cfg["eps"])
        size = delta.shape[0]
    for eps in sorted(eps_seen):  # control: random ±eps on every pixel, the strongest random noise at that bound
        rnd = np.random.default_rng(0).integers(0, 2, (size, size, 3)).astype(np.int16) * 2 - 1
        found[f"noise ±{eps}/255: random (control)"] = rnd * eps
    return dict(sorted(found.items(), key=lambda kv: (int(kv[0].split('/')[0].split('±')[1]), kv[0])))


def add_noise(img_rgb, delta):
    """Crop the centre square the model looks at, resize it to the noise size, add the noise.
    Returns that square (the noise only works at this exact size, so it is what gets classified)."""
    h, w = img_rgb.shape[:2]
    m = min(h, w)
    top, left = (h - m) // 2, (w - m) // 2
    sq = cv2.resize(img_rgb[top:top + m, left:left + m], delta.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    return np.clip(sq.astype(np.int16) + delta, 0, 255).astype(np.uint8)


def find_models():
    """All trained classifiers under runs/, as {dropdown label: weights path}."""
    found = {}
    for w in sorted((ROOT / "runs").glob("*/weights/best.pt")):
        run = w.parent.parent.name
        found[MODEL_LABELS.get(run, run)] = w
    order = list(MODEL_LABELS.values())  # known models first, in MODEL_LABELS order
    return dict(sorted(found.items(), key=lambda kv: order.index(kv[0]) if kv[0] in order else len(order)))


def build_ui(default_weights, imgsz=None, clip_model=None, max_file_size=None, llm=True):
    models = find_models()
    default_weights = Path(default_weights).resolve()
    default_label = next((k for k, v in models.items() if v.resolve() == default_weights), None)
    if default_label is None:  # weights outside runs/
        default_label = str(default_weights)
        models = {default_label: default_weights, **models}
    cache = {}

    def get(label):
        if label not in cache:
            cache[label] = GarbageClassifier(models[label], imgsz)
        return cache[label]

    get(default_label)  # load the default model at startup so the first click is fast

    # attack label -> function(image, size, x, y) returning the attacked image
    attacks = {f"patch: {k}": (lambda im, s, x, y, p=p: paste_patch(im, p, s, x, y)) for k, p in find_patches().items()}
    attacks.update({k: (lambda im, s, x, y, d=d: add_noise(im, d)) for k, d in find_noises().items()})
    NO_ATTACK = "none"
    LLM_FINAL, LLM_ALL = "Final image only", "Every image in the comparison"

    clip_cache = {}

    def get_clip(names):
        """CLIP second opinion (clip_check.py), loaded on first use: the weights are ~1.7 GB."""
        if "clip" not in clip_cache:
            from clip_check import DEFAULT_CLIP, ClipValidator

            clip_cache["clip"] = ClipValidator(names, clip_model or DEFAULT_CLIP)
        return clip_cache["clip"]

    # input-processing filters (defenses.py): per filter an "on" checkbox followed by its parameters
    fspec = [(name, [p.key for p in f.params]) for name, f in FILTERS.items()]

    def parse_filters(fargs):
        settings, i = [], 0
        for name, keys in fspec:
            on, vals = fargs[i], fargs[i + 1:i + 1 + len(keys)]
            i += 1 + len(keys)
            if on:
                settings.append((name, dict(zip(keys, vals))))
        return settings

    def views(img, model_label, attack, side, cx, cy):
        """(classifier, original model view, attacked model view or None) for one uploaded photo."""
        if img.ndim == 2:
            img = np.stack([img] * 3, -1)
        img = np.ascontiguousarray(img[..., :3])  # drop alpha channel if present
        clf = get(model_label)
        clean = model_view(img, clf.imgsz)
        attacked = model_view(attacks[attack](img, side, cx, cy), clf.imgsz) if attack in attacks else None
        return clf, clean, attacked

    def top1(scores):
        t = max(scores, key=scores.get)
        return t, scores[t]

    def run_variants(img, model_label, attack, side, cx, cy, fargs):
        """Classify every version of the photo: original, attacked, and each of those after processing.
        Returns (classifier, [(name, model-view image, scores)], filter settings, error note)."""
        clf, clean, attacked = views(img, model_label, attack, side, cx, cy)
        settings = parse_filters(fargs) if fargs else []
        note = ""
        variants = [("Original", clean)]
        if attacked is not None:
            variants.append(("Attacked", attacked))
        if settings:
            try:
                variants += [(f"{n} + processing", apply_all(im, settings)) for n, im in list(variants)]
            except Exception as e:  # e.g. the autoencoder has not been trained
                note = f"\n\n❌ Processing failed, showing unprocessed results: {type(e).__name__}: {e}"
        return clf, [(n, im, clf(im)) for n, im in variants], settings, note

    def predict(img, model_label, attack=NO_ATTACK, side=0.3, cx=0.65, cy=0.65, use_clip=False, display=GRAY_PHOTO, *fargs):
        if img is None:
            return None, "", None, None, None
        clf, results, settings, note = run_variants(img, model_label, attack, side, cx, cy, fargs)
        ref, _ = top1(results[0][2])  # the answer on the untouched photo, used as the reference
        name, final, scores = results[-1]  # the image a deployed system would classify
        top, conf = top1(scores)
        msg = f"## {top.capitalize()}  ({conf:.1%})\n**Where it goes:** {BIN_HINT.get(top, '-')}"
        if conf < 0.5:
            msg += "\n\n⚠️ Low confidence: the model is unsure. Try a closer photo of a single item."
        if name != "Original":
            msg += f"\n\nThis is the answer for the **{name.lower()}** image; all versions are compared below."
            if settings:
                msg += " Processing: " + ", ".join(n.split(" (")[0] for n, _ in settings) + "."
        msg += note
        table = [[n, t, f"{c:.1%}", f"{s[ref]:.1%}", "same" if t == ref else "CHANGED"]
                 for n, _, s in results for t, c in [top1(s)]]
        pictures = heat_pictures(clf, results, display)
        gallery = [(pic, f"{n}: {top1(s)[0]} {top1(s)[1]:.0%}") for pic, (n, _, s) in zip(pictures, results)]
        clip_scores = None
        if use_clip:
            from clip_check import verdict as clip_verdict

            try:
                clip_scores = get_clip(clf.names)(final)  # the same image YOLOv5 gave its answer for
                msg += "\n\n" + clip_verdict(top, clip_scores)
            except Exception as e:  # e.g. no internet for the first CLIP download, or transformers not installed
                msg += f"\n\n❌ CLIP check failed: {type(e).__name__}: {e}"
        return scores, msg, gallery, clip_scores, table

    def llm_verify(img, model_label, attack, side, cx, cy, provider, llm_model, scope, *fargs):
        """Ask a vision LLM (llm_check.py) about the final image, or about every image in the comparison.
        Runs only when its button is clicked: each image is one paid/rate-limited API call."""
        if img is None:
            return "Upload a photo first."
        import llm_check

        clf, results, _, _ = run_variants(img, model_label, attack, side, cx, cy, fargs)
        todo = results if scope == LLM_ALL else results[-1:]

        def one(r):
            try:
                return llm_check.ask(r[1], clf.names, provider, llm_model or None)
            except Exception as e:  # no key, no network, unknown model, server error ...
                return e

        with ThreadPoolExecutor(4) as ex:
            answers = list(ex.map(one, todo))
        name = results[-1][0]
        out = [f"**{provider} / {llm_model}**, asked about {'every image' if len(todo) > 1 else f'the {name.lower()} image'}."]
        for i, ((n, _, s), a) in enumerate(zip(todo, answers)):
            yolo = top1(s)[0]
            if isinstance(a, Exception):
                out.append(f"- **{n}**: ❌ {type(a).__name__}: {a}")
            elif i == len(todo) - 1:  # the image YOLOv5 gave its final answer for: full verdict
                out.append(f"- **{n}** ({a.seconds:.0f} s): " + llm_check.verdict(yolo, a))
            else:
                mark = "✅" if a.category == yolo else "⚠️"
                out.append(f"- **{n}** ({a.seconds:.0f} s): {mark} LLM **{a.category}**{llm_check.conf_text(a)}, "
                           f"YOLOv5 *{yolo}*. _{a.reason}_")
        return "\n".join(out)

    def sweep(img, model_label, attack, side, cx, cy, filt, *fargs):
        """Vary one filter's main parameter (its other parameters as set on the page) and plot how sure the
        model stays of its answer on the original photo, for the original and the attacked image."""
        if img is None or filt not in FILTERS:
            return None, None
        clf, clean, attacked = views(img, model_label, attack, side, cx, cy)
        f = FILTERS[filt]
        i = 0
        for name, keys in fspec:  # this filter's current slider values
            if name == filt:
                kw = dict(zip(keys, fargs[i + 1:i + 1 + len(keys)]))
            i += 1 + len(keys)
        ref, _ = top1(clf(clean))
        images = [("Original", clean)] + ([("Attacked", attacked)] if attacked is not None else [])
        rows, table = [], []
        for v in f.sweep_values():
            line = [v]
            for n, im in images:
                s = clf(f(im, **{**kw, f.sweep: v}))
                t, c = top1(s)
                rows.append({f.sweep: float(v), f"P({ref})": s[ref], "image": n, "prediction": t})
                line.append(f"{t} {c:.0%}")
            table.append(line)
        df = pd.DataFrame(rows)
        plot = gr.LinePlot(df, x=f.sweep, y=f"P({ref})", color="image", tooltip=["image", f.sweep, "prediction"],
                           y_lim=[0, 1], title=f"{filt}: how sure the model stays of '{ref}'")
        return plot, pd.DataFrame(table, columns=[f.sweep] + [n for n, _ in images])

    if llm:
        try:
            from llm_check import PROVIDERS  # the LLM section only appears when llm_check.py is present
        except ImportError:
            llm = False

    examples_dir = ROOT / "examples"
    examples = sorted(str(p) for p in examples_dir.glob("*.jpg")) if examples_dir.exists() else []

    with gr.Blocks(title="Garbage Classifier (YOLOv5)") as demo:
        gr.Markdown(
            "# ♻️ Garbage Classifier\n"
            "YOLOv5 classification models. Upload a photo of a single piece of garbage, "
            "and switch models to compare them."
        )
        with gr.Row():
            with gr.Column():
                model_dd = gr.Dropdown(list(models), value=default_label, label="Model")
                limit = f" (max {max_file_size})" if max_file_size else ""
                inp = gr.Image(type="numpy", label=f"Garbage image{limit}", sources=["upload", "webcam", "clipboard"])
                btn = gr.Button("Classify", variant="primary")
                clip_cb = gr.Checkbox(
                    False, label="Validate with CLIP (second opinion)",
                    info="An independent zero-shot model checks YOLOv5's answer. The first use downloads about "
                    "1.7 GB and is slow; when both agree, YOLOv5 was right 98.8% of the time on the test set.",
                )
                if llm:
                    with gr.Accordion("🤖 LLM second opinion", open=False):
                        gr.Markdown(
                            "Send the image to a vision LLM and ask which class it shows, with a one-line reason. "
                            "Runs only when you click the button: every image is one API call (it can take a few "
                            "seconds and may cost money). API keys go at the top of `llm_check.py` (or in the "
                            "`PURDUE_API_KEY` / `OPENAI_API_KEY` environment variables)."
                        )
                        provider_dd = gr.Dropdown(list(PROVIDERS), value=list(PROVIDERS)[0], label="Provider")
                        first = list(PROVIDERS.values())[0]
                        llm_model_dd = gr.Dropdown(first, value=first[0], allow_custom_value=True,
                                                   label="Model (must accept images; you can type another name)")
                        llm_scope = gr.Radio([LLM_FINAL, LLM_ALL], value=LLM_FINAL, label="Ask about")
                        llm_btn = gr.Button("🤖 Verify with LLM")
                with gr.Accordion("🧪 Adversarial attack robustness test", open=bool(attacks)):
                    gr.Markdown(
                        "**Patch**: paste a trained adversarial sticker onto the photo; size and position are relative "
                        "to the centre square the model looks at. **Noise**: add a faint trained pattern to the whole "
                        "photo (every colour value changes by at most ±8 or ±16 out of 255); the sliders do not apply. "
                        "*Random (control)* adds untrained noise of the same strength, for comparison. "
                        "All attacks were trained against the default 320px model; try them on the other models too."
                        if attacks else "No attacks yet: train one with `scripts/adv_patch.py` or `scripts/adv_noise.py`."
                    )
                    patch_dd = gr.Dropdown([NO_ATTACK] + list(attacks), value=NO_ATTACK, label="Attack")
                    side_sl = gr.Slider(0.1, 0.5, value=0.3, step=0.05, label="Patch size (fraction of side; 0.3 = 9% of area)")
                    cx_sl = gr.Slider(0.0, 1.0, value=0.65, step=0.05, label="Patch position x")
                    cy_sl = gr.Slider(0.0, 1.0, value=0.65, step=0.05, label="Patch position y")
                with gr.Accordion("🛡️ Input processing (defenses)", open=True):
                    gr.Markdown(
                        "Switch on one or more filters to clean the image **before** the model sees it, and compare "
                        "the results in the table on the right (original vs attacked, with and without processing). "
                        "Filters run on the square the model looks at, in the order listed here. A good defence "
                        "removes the attack *and* leaves the original photo's answer alone."
                    )
                    fctl, sliders, toggles = [], [], []
                    for name, f in FILTERS.items():
                        with gr.Accordion(name, open=False):
                            on = gr.Checkbox(False, label="Use this filter", info=f.help)
                            toggles.append(on)
                            fctl.append(on)
                            for p in f.params:
                                if p.choices:
                                    c = gr.Dropdown(p.choices, value=p.default, label=p.label)
                                    toggles.append(c)
                                else:
                                    c = gr.Slider(p.lo, p.hi, value=p.default, step=p.step, label=p.label)
                                    sliders.append(c)
                                fctl.append(c)
                    with gr.Accordion("📈 Parameter sweep", open=False):
                        gr.Markdown(
                            "Try one filter over its whole parameter range (its other settings as above) on the "
                            "original and the attacked image, and plot how sure the model stays of the original answer."
                        )
                        sweep_dd = gr.Dropdown(list(FILTERS), value="Gaussian blur", label="Filter to sweep")
                        sweep_btn = gr.Button("Run sweep")
            with gr.Column():
                verdict = gr.Markdown()
                label = gr.Label(num_top_classes=5, label="Class probabilities (top 5)")
                clip_label = gr.Label(num_top_classes=3, label="CLIP second opinion (top 3)")
                llm_out = gr.Markdown(label="LLM second opinion")
                compare = gr.Dataframe(
                    headers=["Image", "Prediction", "Conf.", "P(orig.)", "vs orig."], wrap=True,
                    column_widths=["36%", "18%", "14%", "14%", "18%"], interactive=False,
                    label="Comparison. P(orig.) = probability of the original answer (the prediction on the untouched photo)",
                )
                display_rd = gr.Radio([GRAY_PHOTO, GRAY_PATCH, COLOR_PHOTO, NO_HEATMAP], value=GRAY_PHOTO,
                                      label="Heatmap: where the model looked (red = mattered most)")
                gallery = gr.Gallery(label="What the model saw", columns=2, height="auto", object_fit="contain")
                sweep_plot = gr.LinePlot(label="Parameter sweep")
                sweep_table = gr.Dataframe(label="Sweep: prediction at each value", interactive=False)
        base = [inp, model_dd, patch_dd, side_sl, cx_sl, cy_sl]
        ins = base + [clip_cb, display_rd] + fctl
        outs = [label, verdict, gallery, clip_label, compare]
        btn.click(predict, ins, outs, api_name="predict")
        hidden = dict(api_visibility="undocumented")  # same function, so keep it out of the API docs
        inp.change(predict, ins, outs, **hidden)  # upload, paste, webcam or example click
        for ctl in [model_dd, patch_dd, clip_cb, display_rd] + toggles:
            ctl.change(predict, ins, outs, **hidden)
        for ctl in [side_sl, cx_sl, cy_sl] + sliders:
            ctl.release(predict, ins, outs, **hidden)
        if llm:
            provider_dd.change(lambda p: gr.Dropdown(choices=PROVIDERS[p], value=PROVIDERS[p][0]),
                               provider_dd, llm_model_dd, **hidden)
            llm_btn.click(llm_verify, base + [provider_dd, llm_model_dd, llm_scope] + fctl, llm_out,
                          api_name="llm_verify")
        sweep_btn.click(sweep, base + [sweep_dd] + fctl, [sweep_plot, sweep_table], api_name="sweep")
        if examples:
            gr.Examples(examples, inp)  # clicking one fills the image box, which triggers inp.change
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--imgsz", type=int, default=None, help="default: the size each model was trained at")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other devices on your network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    ap.add_argument("--clip-model", default=None, help="Hugging Face CLIP model for the second opinion "
                    "(default openai/clip-vit-large-patch14; openai/clip-vit-base-patch32 is 3x smaller but less accurate)")
    ap.add_argument("--max-file-size", default="10mb",
                    help="largest upload accepted, e.g. 5mb, 500kb, 20mb; 'none' = no limit (default 10mb)")
    ap.add_argument("--no-llm", action="store_true",
                    help="hide the LLM second opinion (e.g. when sharing the page: every click uses your API key)")
    args = ap.parse_args()
    max_size = None if args.max_file_size.lower() in ("none", "0", "") else args.max_file_size.lower()
    build_ui(args.weights, args.imgsz, args.clip_model, max_size, llm=not args.no_llm).launch(
        server_name=args.host, server_port=args.port, share=args.share, max_file_size=max_size)
