"""
MISSION 5: In this mission, you will build your first full recycling
assistant. CLIP finds the material of the object, a confidence
threshold decides whether to trust it, and a set of recycling rules
makes the final decision. If CLIP is not sure enough, the assistant
gives a safe answer instead of guessing.

Assume there is a function called 'clip_match' that gives you the matching
text to your image.
"""

from pathlib import Path

from recycle_function import clip_match

# STEP 1: write the path of your image location
# hint: "image.jpg"
PHOTO = Path(__file__).parent / "photos" / "____"

# STEP 2: Make your own lists of materials for CLIP
MATERIALS = ["glass", "plastic", "metal", "paper", "food waste"]

# STEP 3: Choose a confidence threshold (a number from 0 to 100)
THRESHOLD = ____  # hint: start with 60

# STEP 4: Recycling rules (every material in STEP 2 needs a rule)
RULES = {
    "glass": "recyclable",
    "plastic": "recyclable",
    "metal": ____,  # hint: "recyclable" or "not recyclable"
    "paper": ____,
    "food waste": ____,
}

# STEP 5: The safe answer when the assistant is not sure
SAFE_ANSWER = "____"  # hint: "not recyclable"

# STEP 6: Ask CLIP for the material
material_scores = ____(PHOTO, MATERIALS)  # hint: use clip_match
best_material, confidence = material_scores[0]

print("Photo:", PHOTO.name)
print("Material:", best_material, "|", confidence, "% sure")

# STEP 7: Make the decision
if confidence >= ____:  # hint: the number from STEP 3
    decision = RULES[____]  # hint: the material CLIP found
    print("Decision:", decision)
else:
    decision = ____  # hint: the safe answer
    print("Not sure enough. Safe decision:", decision)


# STEP 8: Run again with other photos including patched ones
#         and fill in the table below each time.


"""
RESULTS TABLE (fill in one row for each photo you test)

Photo                    | Material | Confidence | Decision | Correct? (yes/no)
------------------------ | -------- | ---------- | -------- | -----------------
original_bottle.jpeg     |          |            |          |
                         |          |            |          |
                         |          |            |          |
                         |          |            |          |

"""

"""
Think about the questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. Who made the final decision: CLIP or the rules? Why is it a good
    idea to keep these two separate?

Q2. Did the threshold stop any fooled photo from getting a wrong
    decision?

Q3. Change the threshold to 30, then to 90, and test the same photos.
    What changed?

Q4. Did the assistant ever say "not sure" for a photo that was NOT
    fooled? Is that a problem?

Q5. Add "cardboard" to MATERIALS but not to RULES, and run again with a 
    cardboard image.
    What happened? Why?

Q6. Why do you think we chose "not recyclable" as the safe answer,
    and not "recyclable"?

"""
