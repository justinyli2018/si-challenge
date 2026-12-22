"""The public website: a simple recycling assistant, plus the attack lab from app.py in a second tab.

Run:   .venv/bin/python website.py            (then open http://127.0.0.1:7860)
       .venv/bin/python website.py --share    (temporary public link)
"""
import argparse

import gradio as gr
import numpy as np

from app import BIN_HINT, DEFAULT_WEIGHTS, ROOT, GarbageClassifier, build_ui
from heatmap import COLOR_PHOTO, GRAY_PHOTO, NO_HEATMAP, compute_heat, show_heat
from recycling_rules import NOT_SURE, decide


# Fixed box heights in pixels, so nothing moves when an answer appears
RESULT_HEIGHT = 260
LABEL_HEIGHT = 212
GAP = 16  # Gradio's space between two boxes
PHOTO_HEIGHT = RESULT_HEIGHT + GAP + LABEL_HEIGHT  # as tall as the two boxes on the right together

CSS = f"""
#decision, #decision div {{ padding: 0; }}  /* remove Gradio's own padding around the box */
#prediction {{ height: {LABEL_HEIGHT}px; }}
@media (max-width: 768px) {{ #photo {{ height: 320px !important; }} }}  /* phones: keep the answer close */
"""

# Background colour of the result box (dark enough for white text)
COLORS = {
    "Recyclable": "#15803d",  # green
    "Compost": "#4d7c0f",  # olive
    "Donate or textile recycling": "#1d4ed8",  # blue
    "Special drop-off": "#b45309",  # orange
    "Not recyclable": "#b91c1c",  # red
    NOT_SURE: "#4b5563",  # grey
}


def result_box(decision, category="", details="", color="#6b7280"):
    """The big coloured box with the answer. Its size never changes."""
    text = "color:white !important; line-height:1.25;"
    return (
        f'<div style="background:{color}; border-radius:12px; padding:16px; height:{RESULT_HEIGHT}px; box-sizing:border-box; '
        'display:flex; flex-direction:column; justify-content:center; gap:12px; text-align:center;">'
        f'<div style="{text} font-size:clamp(26px, 3vw, 36px); font-weight:800;">{decision}</div>'
        f'<div style="{text} font-size:clamp(20px, 2.2vw, 26px); font-weight:600;">{category}</div>'
        f'<div style="{text} font-size:17px;">{details}</div>'
        "</div>"
    )


EMPTY_BOX = result_box("Add a photo to start", details="Your answer will appear here.")


def make_answer(classifier):
    """Returns the function that runs when a visitor picks a photo."""

    def answer(photo, display=GRAY_PHOTO):
        if photo is None:
            return EMPTY_BOX, None, None
        if photo.ndim == 2:  # black-and-white photo: the model expects 3 colour channels
            photo = np.stack([photo] * 3, -1)
        heat, view, scores = compute_heat(classifier, photo[..., :3])  # [..., :3] drops transparency
        decision, material, confidence = decide(scores)
        if decision == NOT_SURE:
            category = f"Best guess: {material.capitalize()}"
            details = f"The AI is only {confidence:.0f}% sure. Try a closer photo of one item on a plain background."
        else:
            category = f"Category: {material.capitalize()}"
            details = BIN_HINT[material]
        return result_box(decision, category, details, COLORS[decision]), scores, show_heat(view, heat, display)

    return answer


def build_website(weights=DEFAULT_WEIGHTS, max_file_size=None):
    answer = make_answer(GarbageClassifier(weights))
    examples = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))

    # delete_cache: remove visitors' uploaded photos after about an hour (times are in seconds)
    with gr.Blocks(title="Recycling Assistant", delete_cache=(600, 3600)) as site:
        with gr.Tab("♻️ Recycling assistant"):
            gr.Markdown("# ♻️ Can I recycle this?\nTake or upload a photo of **one item** to find out where it goes.")
            with gr.Row():
                with gr.Column():
                    photo = gr.Image(type="numpy", label="Your photo", height=PHOTO_HEIGHT, elem_id="photo", sources=["upload", "webcam", "clipboard"])
                with gr.Column():
                    result = gr.HTML(EMPTY_BOX, elem_id="decision")
                    top3 = gr.Label(num_top_classes=3, elem_id="prediction", label="Check the AI's work: what it thinks it sees")
            gr.Examples(examples, photo, label="Or try an example")
            with gr.Row():
                with gr.Column():
                    looked = gr.Image(label="Where the AI looked", height=360, interactive=False)
                with gr.Column():
                    display = gr.Radio([GRAY_PHOTO, COLOR_PHOTO, NO_HEATMAP], value=GRAY_PHOTO, label="How to show it")
                    gr.Markdown(
                        "**Red** areas mattered most for the answer. If the red is on the background or a sticker "
                        "instead of your item, don't trust the answer.\n\n"
                        "This shows *where* the AI looked, not whether it is right."
                    )
            gr.Markdown("*The AI can be wrong, and recycling rules differ from place to place. When in doubt, check your local rules.*")
            outputs = [result, top3, looked]
            photo.change(answer, [photo, display], outputs, api_name="recycle")
            display.change(answer, [photo, display], outputs, api_visibility="undocumented")
        with gr.Tab("🧪 Try to fool the AI"):
            build_ui(weights, max_file_size=max_file_size)  # adds itself to this tab
    return site


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 = reachable from other devices on your network")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    ap.add_argument("--max-file-size", default="10mb", help="largest upload accepted, e.g. 5mb; 'none' = no limit")
    args = ap.parse_args()
    max_size = None if args.max_file_size.lower() in ("none", "0", "") else args.max_file_size.lower()
    build_website(args.weights, max_size).launch(
        server_name=args.host, server_port=args.port, share=args.share, max_file_size=max_size, css=CSS)
