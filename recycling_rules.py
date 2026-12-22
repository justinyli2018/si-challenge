"""Turns the model's scores into a recycling decision (the idea from mission.py/mission5.py).

The model only says which material it sees. The rules below decide what to do with it, and if the
model is not sure enough, the assistant says so instead of guessing.
"""

THRESHOLD = 60  # confidence (0 to 100) needed before we trust the model

NOT_SURE = "Not sure: check your local rules"

# Every material the model knows needs a rule. Real rules differ from place to place.
RULES = {
    "battery": "Special drop-off",
    "biological": "Compost",
    "cardboard": "Recyclable",
    "clothes": "Donate or textile recycling",
    "glass": "Recyclable",
    "metal": "Recyclable",
    "paper": "Recyclable",
    "plastic": "Recyclable",
    "shoes": "Donate or textile recycling",
    "trash": "Not recyclable",
}


def decide(scores, threshold=THRESHOLD):
    """scores: {material: probability from 0 to 1}, as returned by GarbageClassifier in app.py.
    Returns (decision, best material, confidence from 0 to 100)."""
    material = max(scores, key=scores.get)
    confidence = scores[material] * 100
    if confidence >= threshold and material in RULES:
        decision = RULES[material]
    else:
        decision = NOT_SURE
    return decision, material, confidence
