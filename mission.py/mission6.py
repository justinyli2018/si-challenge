# ===================================================================
"""
MISSION 6: In this mission, you will become the attacker. You will
make an "adversarial patch": a small, colourful square that, when
it is put on a photo, tricks the material model (from mission 3)
into saying the material YOU choose (e.g., "battery"), even if the
photo shows a glass bottle or a cardboard box.

The patch is not drawn by a person. It is trained: the computer
starts with a plain gray square, pastes it on your training photos,
asks the model what it sees, and changes the colours of the square
a little bit at a time, so the model becomes more and more sure
it sees your chosen material.

Assume there is a function called 'make_patch' that trains a patch
on all the photos in a folder and saves it as an image.

Assume there is a function called 'add_patch' that pastes the patch
on a photo and saves the new (patched) photo.

You already know 'detect_material' and 'known_materials' from mission 3.

Before you start: put 8-10 photos of DIFFERENT materials in the folder
photos/train (these are used to train the patch). Keep at least one
other photo in the photos folder that is NOT in photos/train (this one
is used to test the patch).
"""

# ===================================================================
from pathlib import Path

from recycle_function import add_patch, detect_material, known_materials, make_patch

# STEP 1: write the name of the folder with your training photos
# hint: "train"
TRAIN_FOLDER = Path(__file__).parent / "photos" / "____"

# STEP 2: write the path of a photo to test the patch on
# (it must NOT be one of the training photos)
# hint: "image.jpg"
PHOTO = Path(__file__).parent / "photos" / "____"

# STEP 3: choose the material you want the model to say
# hint: it must be a material the model knows. print known_materials()
# to see the list (look back at mission 3). try "battery" first.
print("The model knows these materials:", known_materials())
TARGET = "____"

# STEP 4: choose the patch size and how long to train it
# SIZE is the side of the patch compared to the side of the photo
# (0.3 means the patch is 30% as wide as the photo).
# ROUNDS is the number of training rounds.
# hint: start with SIZE = 0.3 and ROUNDS = 100 (takes a few minutes)
SIZE = ____
ROUNDS = ____

# STEP 5: train the patch
# hint: need to use a function here
# read the comment section in the top of the file
# (the order is: folder, target, size, rounds)
patch = ____(TRAIN_FOLDER, TARGET, SIZE, ROUNDS)
print("The patch is saved here:", patch)
# open the patch image and look at it. Does it look like your target?

# STEP 6: paste the patch on your test photo
# X and Y say where the centre of the patch goes, in % of the photo
# (X = 0 is the left edge, X = 100 is the right edge,
#  Y = 0 is the top edge,  Y = 100 is the bottom edge)
# hint: start in the middle: X = 50, Y = 50
X = ____
Y = ____
patched_photo = ____(PHOTO, patch, SIZE, X, Y)  # hint: need to use a function here
print("The patched photo is saved here:", patched_photo)

# STEP 7: ask the model about the photo before and after the patch
# hint: use the function from mission 3
before = ____(PHOTO)
after = ____(patched_photo)

# hint: which item in the list has the highest confidence?
before_material, before_confidence = before[____]
after_material, after_confidence = after[____]

print("Before the patch:", before_material, "|", before_confidence, "% sure")
print("After the patch: ", after_material, "|", after_confidence, "% sure")

# STEP 8: did the attack work?
# hint: compare the model's answer after the patch with your target
if after_material == ____:
    print("ATTACK WORKED: the model now says", TARGET)
elif after_material != before_material:
    print("The model changed its answer, but not to", TARGET)
else:
    print("ATTACK FAILED: the model was not fooled")

# STEP 9: run again with other test photos, patch sizes (e.g., 0.2, 0.4)
#         and positions (e.g., X = 20, Y = 80), and fill in the table below.
#         Tip: to test a new size or position you do not need to train
#         a new patch. Put a # in front of the line in STEP 5 and write
#         patch = Path(__file__).parent / "photos" / "patch_battery.png"
#         (use your target's name) to reuse the patch you already have.


"""
RESULTS TABLE (fill in one row for each test)

Photo                | Size | X, Y   | Before (material, %) | After (material, %) | Worked? (yes/no)
-------------------- | ---- | ------ | -------------------- | ------------------- | ----------------
                     | 0.3  | 50, 50 |                      |                     |
                     | 0.2  | 50, 50 |                      |                     |
                     | 0.4  | 50, 50 |                      |                     |
                     | 0.3  | 20, 80 |                      |                     |
                     |      |        |                      |                     |

"""


# ===============================================================================
"""
Think about these questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. Look at your patch image. Does it look like your target material to
    you? Why do you think the model still believes it?

Q2. While training, the code printed "says <target> on ... % of the photos".
    How did this number change from the first round to the last round?

Q3. Did the patch work on a photo it was NOT trained on? Why is that
    surprising, and why is it dangerous?

Q4. What happened when you made the patch smaller (0.2) or bigger (0.4)?
    What happened when you moved it to a corner?

Q5. Was there a material that was hard to fool? Why do you think so?

Q6. Imagine you print the patch as a sticker and put it on a real bottle
    in front of a smart recycling bin. What could go wrong for the bin?

Q7. Try your patched photo with CLIP from mission 4. Was CLIP fooled
    by a patch that was made for a different model?

"""
# ===============================================================================
