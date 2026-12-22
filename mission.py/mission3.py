# ===================================================================
"""
MISSION 3: In this mission, you will understand, for a given image,
what materials (e.g., plastic, glass) the model will identify, how
confident the model is about those detections, how to identify
the most confident one, and what the material space is. (Please note
that in previous missions, we detected object types.)

Assume there is a function called 'detect_material' that gives what
materials are there in an image.

Assume there is a function called 'known_materials' that gives all the
possible materials the model can identify.
"""

# ===================================================================
from pathlib import Path
from recycle_function import detect_material, known_materials

# STEP 1: write the path of your image location
# hint: "image.jpg"
PHOTO = Path(__file__).parent / "photos" / "____"


# STEP 2: chose a confidence threshold (between 0 - 100).
# you can try with different numbers. start with 50.
THRESHOLD = ____


# SETP 3: ask the model to detect materials for a given image
# hint: need to use a function here
# read the comment section in the top of the file
materials = ____(PHOTO)


# STEP 4: print all the detected materials with the model confidence
# hint: think where we have stored the detected materials
print("Material scores:")
for name, confidence in ____:
    print(" -", name, "|", confidence, "% sure")

# STEP 5: identify the most likely material and check whether model is
# actually confident with it
# hint: use the correct list index here (use the knowledge from mission 1 and 2)
main_material, main_confidence = materials[____]


if main_confidence >= ____:
    print("Material:", main_material, "|", main_confidence, "% sure")
else:
    print(
        "Not sure. The best guess is", main_material, "with only", main_confidence, "%"
    )

# STEP 6: Which materials does this model know?
# hint: need to use a function here
# read the comment section in the top of the file
model_knows = ____()
print("This model knows these materials:", model_knows)


"""
Think about the questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. What does this model identify, compared to the model in mission 1?

Q2. Which materials can this model identify?

Q3. Try an object made of a material that is not in the list (e.g., a
    battery or food). What did the model say?

Q4. Try a plastic bottle with a "GLASS" label. Did the label change
    the model's answer?
"""
