# ===================================================================
"""
MISSION 1: In this mission, you will understand, for a given image,
what objects (e.g., cup, bottle) the model will identify, how
confident the model is about those detections, how to identify
the most confident one, what the object space is, and whether it
can identify materials (e.g., plastic, glass).

Assume there is a function called 'detect_objects' that gives what
objects are there in an image.

Assume there is a function called 'known_objects' that gives all the
possible objects YOLO can identify.
"""

# ===================================================================
from pathlib import Path
from recycle_function import detect_objects, known_objects

# STEP 1: write the path of your image location
# hint: "image.jpg"
PHOTO = Path(__file__).parent / ".." / "examples" / "battery.jpg"

# SETP 2: ask the AI model (YOLO) to detect objects for a given image
# hint: need to use a function here
# read the comment section in the top of the file
objects = detect_objects(PHOTO)

# STEP 3: print all the detected objects
# hint: think where we have stored the detected objects
print("Model (YOLO) found these objects:")
for name, confidence in objects:
    print(" -", name, "|", confidence, "% sure")


# STEP 4: how many objects were identified by the model
# hint: think where we have stored the detected objects
print("Number of objects found:", len(objects))

# STEP 5: identify the main object that the YOLO is most confidence that the image has that object
# hint: think which item in the list has the highest confidence
# (look at the order of the print statement in STEP 3)
if len(objects) > 0:
    main_name, main_confidence = objects[0]
    print("Main object:", main_name, "|", main_confidence, "% sure")
else:
    print("YOLO did not find any objects it knows")

# STEP 6: can YOLO identify materials?
# hint: need to use a function here
# read the comment section in the top of the file
yolo_knows = known_objects()
print("Does YOLO know about 'glass'?  ", "glass" in yolo_knows)
print("Does YOLO know about 'plastic'?  ", "plastic" in yolo_knows)


# ===============================================================================
"""
Think about these questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. What is the model we used here?

Q2. Did the model tell you the material the objects are made of?

Q3. Did the model find objects that you didn't want the model to identify? 
    If yes, what are they?

Q4. Try changing the image to find something that the model doesn't know how 
    to identify.

Q5. Do you think this model is enough for the recycling assistant to decide
    whether an object can be recycled or not when an image is given?

"""
# ===============================================================================
