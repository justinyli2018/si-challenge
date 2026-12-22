"""
MISSION 4: In this mission, you will use a different model called CLIP.
Unlike the models in previous missions, CLIP does not have a fixed list
of things it can identify. Instead, you give it your own list of words,
and it tells you which word matches the image best. You will use it to
find the object and the material of an item in normal and fooled
images, and find out which one CLIP is more robust for.


Assume there is a function called 'clip_match' that gives you the matching
text to your image.
"""

from pathlib import Path

from recycle_function import clip_match

# STEP 1: write the path of your image location
# hint: "image.jpg"
PHOTO = Path(__file__).parent / "photos" / "____"

# STEP 2: Write the correct answers for your item
TRUE_OBJECT = "____"  # hint: "bottle"
TRUE_MATERIAL = "____"  # hint: "plastic"

# STEP 3: Make your own lists of words for CLIP
# hint: add more objects and materials that are match with your imageset
OBJECTS = ["bottle", "cup", "can", "box", ____]
MATERIALS = ["glass", "plastic", "metal", "paper", ____]

# STEP 4: Ask CLIP for the object and the material
# hint: need to use a function here
# read the comment section in the top of the file
object_scores = ____(PHOTO, OBJECTS)
material_scores = ____(PHOTO, MATERIALS)

# Best matching object and material
best_object, object_confidence = object_scores[0]
best_material, material_confidence = material_scores[0]

print("Photo:", PHOTO.name)
print("Object:  ", best_object, "|", object_confidence, "% sure")
print("Material:", best_material, "|", material_confidence, "% sure")

# STEP 5: Was CLIP fooled?
# hint: here, you need to compare the detected object and material
# with the real object and material name
if best_object == ____:
    print("Object:   correct")
else:
    print("Object:   FOOLED")

if best_material == ____:
    print("Material: correct")
else:
    print("Material: FOOLED")

# STEP 6: Change the photo in STEP 1 and redo the steps
#         and fill in the table below each time.
#         Also, try the images that previous models incorrecly classified

"""
RESULTS TABLE (fill in one row for each photo you test)

Photo                      | Object (correct/FOOLED) | Material (correct/FOOLED)
-------------------------- | ----------------------- | -------------------------
original_bottle.jpeg       |                         |
                           |                         |
                           |                         |
                           |                         |

Total FOOLED               |                         |

"""

"""
Think about the questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. What did you have to give CLIP before running it, that the
    earlier models did not need?

Q2. How many objects or materials can CLIP predict, compared to the
    models in the previous missions? What decides that number?

Q3. Did CLIP make more mistakes on the object or on the material?
    Which one is CLIP better at?

Q4. When CLIP was fooled, was it still very sure of its answer (confidence)?

Q5. Would you trust CLIP alone to decide if something can be
    recycled? Why or why not?

"""
