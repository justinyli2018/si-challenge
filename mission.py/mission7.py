# ===================================================================
"""
MISSION 7: In this mission, you will become the defender. Instead of
changing the model, you will clean up ("preprocess") every photo
BEFORE the model sees it, and check whether that removes the attack.
You will try three classic preprocessing defenses:

  - Gaussian blur:    makes the photo a little blurry, which smooths
                      away tiny pixel changes.
  - JPEG compression: saves the photo as a lower quality JPEG, which
                      throws away fine details people hardly notice.
  - Median filter:    replaces every pixel by the middle value of the
                      pixels around it, which removes single odd pixels.

You will test them on two kinds of attacks:
  - the adversarial PATCH you made in mission 6 (big and visible), and
  - an adversarial NOISE: tiny pixel changes spread over the whole
    photo that you can hardly see, but that also fool the model.

Assume there is a function called 'add_noise' that adds an adversarial
noise to a photo, so that the model says the material you choose.

Assume there are functions called 'gaussian_blur', 'jpeg_compress' and
'median_filter' that each apply one defense to a photo and save the
cleaned photo.

You already know 'detect_material' from mission 3.
"""

# ===================================================================
from pathlib import Path

from recycle_function import (
    add_noise,
    detect_material,
    gaussian_blur,
    jpeg_compress,
    median_filter,
)

# STEP 1: write the path of a normal (clean) photo, and its real material
# hint: use the same photo you tested in mission 6
PHOTO = Path(__file__).parent / "photos" / "____"
TRUE_MATERIAL = "____"  # hint: "glass"

# STEP 2: write the path of the patched photo you made in mission 6
# hint: it ends with "_patched.png"
PATCHED_PHOTO = Path(__file__).parent / "photos" / "____"

# STEP 3: make a noise-attacked photo
# NOISE_STRENGTH is how much each pixel may change, out of 255.
# hint: TARGET = "battery", NOISE_STRENGTH = 8
TARGET = "____"
NOISE_STRENGTH = ____
noisy_photo = ____(PHOTO, TARGET, NOISE_STRENGTH)  # hint: need to use a function here
print("The noisy photo is saved here:", noisy_photo)
# open the clean photo and the noisy photo side by side.
# Can you see the difference?

# STEP 4: choose the strength of each defense
# BLUR_STRENGTH: how blurry (hint: start with 1.0; try 0.5 to 3)
# JPEG_QUALITY:  from 1 (worst) to 100 (best) (hint: start with 50)
# MEDIAN_SIZE:   an odd number: 3, 5, 7, ... (hint: start with 3)
BLUR_STRENGTH = ____
JPEG_QUALITY = ____
MEDIAN_SIZE = ____

# STEP 5: the photos we want to test
# hint: the clean photo, the noisy photo (from STEP 3) and the patched
# photo (from STEP 2)
PHOTOS_TO_TEST = [
    ("clean", PHOTO),
    ("noise", ____),
    ("patch", ____),
]

# STEP 6: apply every defense to every photo and ask the model
for label, photo in PHOTOS_TO_TEST:
    print()
    print("Photo:", label)

    # hint: need to use one function in each line
    # read the comment section in the top of the file
    versions = [
        ("no defense   ", photo),
        ("Gaussian blur", ____(photo, BLUR_STRENGTH)),
        ("JPEG         ", ____(photo, JPEG_QUALITY)),
        ("median filter", ____(photo, MEDIAN_SIZE)),
    ]

    for defense, image in versions:
        # hint: which item in the list has the highest confidence?
        material, confidence = detect_material(image)[____]

        # hint: compare the model's answer with the real material
        if material == ____:
            result = "correct"
        else:
            result = "FOOLED"
        print("  ", defense, "|", material, "|", confidence, "% sure |", result)

# STEP 7: Run again with weaker and stronger defenses (change STEP 4),
#         and fill in the table below with "correct" or "FOOLED".
#         Also try a stronger noise (NOISE_STRENGTH = 16).


"""
RESULTS TABLE (fill in one row for each setting you test)

Defense        | Setting      | Clean photo | Noise photo | Patch photo
-------------- | ------------ | ----------- | ----------- | -----------
no defense     |  -           |             |             |
Gaussian blur  | 0.5          |             |             |
Gaussian blur  | 1.0          |             |             |
Gaussian blur  | 3.0          |             |             |
JPEG           | quality 90   |             |             |
JPEG           | quality 50   |             |             |
JPEG           | quality 10   |             |             |
median filter  | size 3       |             |             |
median filter  | size 5       |             |             |
median filter  | size 9       |             |             |

"""


# ===============================================================================
"""
Think about these questions after you finish all the steps in this mission.
This will be useful for your project report.

Q1. Could you see the adversarial noise with your eyes? Could you see the
    patch? Which attack is more "sneaky"?

Q2. Which defense removed the noise attack best? Which settings worked?

Q3. Did any defense remove the patch attack? Why do you think the patch
    is so much harder to remove than the noise?
    (hint: think about how big the changes are and how many pixels change)

Q4. What happened to the CLEAN photo when a defense was too strong
    (e.g., blur 3.0, JPEG quality 10, median size 9)? Why is this a problem
    for a recycling assistant?

Q5. Is there one setting that keeps the clean photo correct AND removes
    the noise attack? Is it the same for every photo you tried?

Q6. In this mission, the attacker did not know about our defense. What do
    you think a smart attacker would do if they knew we use, for example,
    JPEG compression?

Q7. Which defense would you put in your recycling assistant, and with
    which setting? Would you also keep the confidence threshold from
    mission 5? Why?

"""
# ===============================================================================
