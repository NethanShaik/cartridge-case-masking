# Cartridge Case Masking
Computer Vision Pipeline that masks breech-face impression, aperture shear, firing pin shear, firing pin impression and drag.

# Dataset
All Images are selected from the NIST Ballistics Toolmark Research Database (NBTRD), an open-access research database of bullet and cartridge case toolmark data.

The images are 2D reflectance microscope photos (2592 × 1944 px), centred on the primer.

Source: https://tsapps.nist.gov/NRBTD/

# Approach

A rule-based computer vision pipeline using OpenCV is used for masking the regions of breech-face impression, aperture shear, firing pin shear, firing pin impression and drag.

Regions are detected in dependency order (the aperture shear search needs the firing
pin mark and drag direction first), and painted in the order given in the brief.

All sizes are relative to the primer radius, so the method works at different zoom levels.

## How to run

pip install -r requirements.txt


Results are saved to output: one side-by-side image per input.

