# ===================================================================
"""
MISSION 2: This is almost the same as mission 1, but with a small but
important change. In this mission, you will learn how to use
a threshold to control the model outputs and filter the output to
keep only the main object of the image.

Assume there is a function called 'detect_objects' that gives what
objects are there in an image.
"""

# ===================================================================
from pathlib import Path
from recycle_function import detect_objects

# STEP 1: write the path of your image location
# hint: "image.jpg"
PHOTO = Path(__file__).parent / "photos" / "____"


# STEP 2: chose a confidence threshold (between 0 - 100).
# you can try with different numbers. start with 50.
THRESHOLD = ____


# SETP 3: ask the AI model (YOLO) to detect objects for a given image
objects = detect_objects(PHOTO)

# STEP 4: split the objects into "keep" and "ignore"
# hint: need to use the threshold here, and the relavant list
# to fill the spaces
keep = []
ignore = []

for name, confidence in objects:
    if confidence >= ____:
        keep.append((name, confidence))
    else:
        ____.append((name, confidence))

# STEP 5: Print the results
print("Threshold:", THRESHOLD, "%")

print("Kept objects:")
for name, confidence in ____:  # hint: the list of objects we keep
    print("  -", name, "|", confidence, "% sure")

print("Ignored objects:")
for name, confidence in ____:  # hint: the list of objects we ignore
    print("  -", name, "|", confidence, "% sure")

# STEP 6: identify the main object that the YOLO is most confidence that the image has that object
# hint: think which item in the list has the highest confidence
# this time use the correct list
if len(keep) > 0:
    main_name, main_confidence = ____[0]
    print("Main object:", main_name, "|", main_confidence, "% sure")
else:
    print("No object passed the threshold")

# STEP 7: Run the code again with different thresholds
#         (for example 20, 50, 80, 95) and see what changes.


# ===============================================================================
"""
Think about these questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. What happen to the number of kept objects when you increase the threshold?

Q2. Which threshold kept only the main object in your photo?

Q3. What happen when the threshold was too high? (e.g., 95, 99). What is the
    insight you get from that?

Q4. Do you think one threshold works for every photo? why?

"""
# ===============================================================================
