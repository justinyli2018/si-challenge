"""Defenses a visitor can choose from. Each one decides whether to trust the AI's answer.

Every defense except "No defense" also uses the confidence threshold from recycling_rules.py.
How well they work: scripts/safety_eval.py, results in runs/safety_eval/results.md.
"""
from functools import lru_cache

import cv2
import numpy as np

from defenses import compress, gaussian_blur, median
from recycling_rules import NOT_SURE, THRESHOLD, decide

NO_DEFENSE = "No defense"
CONFIDENCE = "Confidence check"
CLEAN_UP = "Photo clean-up"
SECOND_AI = "Second opinion"
BLUR_TEST = "Blur test"
FOCUS = "Focus check"

EXPLANATIONS = {
    NO_DEFENSE: "The site always gives the AI's best guess, even when the AI is unsure or being tricked.",
    CONFIDENCE: f"The site only answers when the AI is at least {THRESHOLD}% sure. Otherwise it says \"Not sure\".\n\n"
    "**Weak spot:** a good trick can make the AI very sure of a wrong answer.",
    CLEAN_UP: "Before the AI looks, we smooth the photo and compress it, like a messaging app does. This wipes out "
    "tiny changes that people can't see.\n\n**Good against:** faint noise. **Weak spot:** a patch is too big to wipe out.",
    SECOND_AI: "We ask a different AI, called CLIP, the same question. If the two disagree, the site says \"Not sure\". "
    "A trick made for one AI often fails on another.\n\n**Weak spot:** CLIP makes mistakes too, so normal photos get "
    "\"Not sure\" more often. The first use downloads about 600 MB.",
    BLUR_TEST: "We find the spot the AI cared about most, blur it, and ask again. If the answer changes, it depended on "
    "that one spot, so the site says \"Not sure\".\n\n**Good against:** patches. **Weak spot:** sometimes the spot "
    "really is the important part of your item.",
    FOCUS: "We check the heatmap. On a normal photo the AI looks at several parts of the item. If almost all its "
    "attention is on one small spot, that could be a sticker or a trick, so the site says \"Not sure\".\n\n"
    "**Good against:** patches. **Weak spot:** faint noise covers the whole photo, so there may be no single spot to find.",
}

SPOT = 0.35  # side of the "small spot", as a fraction of the photo side
MAX_FOCUS = 0.6  # more than this share of the heat inside one small spot is suspicious


@lru_cache(maxsize=1)
def load_second_ai(names):
    from clip_check import ClipValidator  # loaded only when someone picks it: it is big

    return ClipValidator(names, "openai/clip-vit-base-patch32")


def hottest_spot(heat):
    """Returns (share of all heat inside it, top, left, side) for the small square with the most heat."""
    size = heat.shape[0]
    side = round(SPOT * size)
    half = side // 2
    average = cv2.blur(heat, (side, side), borderType=cv2.BORDER_CONSTANT)[half:size - half, half:size - half]
    top, left = np.unravel_index(average.argmax(), average.shape)
    return average.max() * side * side / max(heat.sum(), 1e-8), top, left, side


def check(defense, classifier, view, heat, scores):
    """view, heat, scores: from heatmap.compute_heat.
    Returns (decision, material, confidence, reason). reason is empty unless the decision is NOT_SURE."""
    if defense == NO_DEFENSE:
        return (*decide(scores, threshold=0), "")
    if defense == CLEAN_UP:
        scores = classifier(median(compress(view, "JPEG", 50), 3))

    decision, material, confidence = decide(scores)
    if decision == NOT_SURE:
        return decision, material, confidence, f"The AI is only {confidence:.0f}% sure. Try a closer photo of one item."

    reason = ""
    if defense == SECOND_AI:
        other_scores = load_second_ai(tuple(classifier.names))(view)
        other = max(other_scores, key=other_scores.get)
        if other != material:
            reason = f"A second AI disagrees: it thinks this is {other}."
    elif defense == BLUR_TEST:
        _, top, left, side = hottest_spot(heat)
        blurred = view.copy()
        blurred[top:top + side, left:left + side] = gaussian_blur(view, 20)[top:top + side, left:left + side]
        new_scores = classifier(blurred)
        new = max(new_scores, key=new_scores.get)
        if new != material:
            reason = f"When we blur one small spot, the AI changes its answer to {new}."
    elif defense == FOCUS and hottest_spot(heat)[0] > MAX_FOCUS:
        reason = "The AI is focusing on one small spot, which could be a sticker or a trick."
    return (NOT_SURE if reason else decision), material, confidence, reason
