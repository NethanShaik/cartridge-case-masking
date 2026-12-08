# Cartridge Case Masking
Computer Vision Pipeline that masks breech-face impression, aperture shear, firing pin shear, firing pin impression and drag.

![NBIDE R BF 011](output/NBIDE%20R%20BF%20011.png)

*Left: original. Right: breech-face impression (red), aperture shear (green), firing pin shear (purple), firing pin impression (light blue) and firing pin drag (blue arrow). All results are in the [`output/`](output/) folder.*

# Dataset
All Images are selected from the NIST Ballistics Toolmark Research Database (NBTRD), an open-access research database of bullet and cartridge case toolmark data.

The images are 2D reflectance microscope photos (2592 × 1944 px), centred on the primer.

| File prefix | NBTRD study | Firearm |
|---|---|---|
| `NBIDE R BF`, `NBIDE S BF` | NBIDE | Ruger 9mm |
| `CWRBF` | Cary Persistence | Ruger P89, 9mm |
| `TWRBF` | Weller (2012) P95 | Ruger P95DC, 9mm |
| `Lightstone SW` | Lightstone (2010) S&W Sigma | Smith & Wesson 40VE (Sigma), .40 S&W (listed by NIST as 40/10 mm) used to test a different calibre without retuning|

Source: https://tsapps.nist.gov/NRBTD/

# Approach

A rule-based computer vision pipeline using OpenCV is used for masking the regions of breech-face impression, aperture shear, firing pin shear, firing pin impression and drag.

Regions are detected in dependency order (the aperture shear search needs the firing
pin mark and drag direction first), and painted in the order given in the brief.

All sizes are relative to the primer radius, so the method works at different zoom levels.

# Method in detail

### 1. Primer Detection (`primer.py`)

**`find_primer(gray)`**

1. The image is shrunk to 800 px wide and smoothed with a median blur, which replaces each pixel with the middle value of its neighbours. This allows us to remove the speckle from scratches and glare but keeps sharp edges such as the primer rim.

2. The Hough Circle transform finds candidate circles. The edge pixels vote for the centres of circles they could lie on, and centers with many votes become candidates. Only radii between 30% and 45% of the image height are allowed, so the small firing pin ring and the large outer case ring are skipped.

3. The primer is the candidate that is:

    - near the image center
    -  bright just inside its edge and dark just outside it (i.e, the primer face against the dark gap around it). This is measured with the ring_mean: the average brightness of a thin ring, using each pixel's distance from the center:

    d² = (x − cx)² + (y − cy)² (squared distance from Pythogaras Theorem)

### 2. Firing Pin Mark, Firing Pin Shear, Firing Pin Impression and Drag (`mask.py`)

**`find_pin_mark(gray, cx, cy, r)`**: the whole dark firing pin mark

1. Gaussian Blur smooths the grainy surface.

2. The search is limited to a circle covering 60% of the primer radius, because the firing pin strikes near the center.

3. Otsu's method picks the brightness threshold automatically. It tries every cut-off value and keeps the one that best separates the pixels into a dark group and a light group. The darker pixels form the firing pin mark.

4. Morphological Opening (erosion, then dilation) with a large kernel (55 × 55) removes specks and cuts thin bridges between the pit and the dark ring around it.

5. Connected components split the dark pixels into blobs, the largest blob closest to the primer center is kept and holes (bright reflections inside the pit) are filled.

**`split_pin_mark(pin)`**: purple (round pit) and light blue (tail)

1. The distance transform gives each pixel's distance to the edge of the mark. The pixel farthest from any edge is the center of the pit.

2. Radial profile: the code looks in 72 directions around the pit centre (one every 5 degrees) and records how far the mark reaches in each direction. The angle of each pixel is found with arctan2.

3. The median of these 72 distances is the pit's normal radius. The drag tail only affects a few directions, so the median ignores it.

4. Purple (firing pin shear) is a circle of that radius, scaled by purple_scale (0.85). Light blue (firing pin impression) is the part of the mark outside purple, kept only in the direction of the drag (within 35° either side of the direction where the mark reaches farthest). This removes shadows around the pit, so only the drag tail is coloured light blue.

**`find_drag(light_blue, center, core_r)`**: the drag arrow

The tip of the arrow is the light-blue pixel that is farthest from the pit centre. It is only accepted as drag if it reaches at least 15% beyond the pit radius; otherwise the mark is considered round.

### 3. Aperture Shear (`shear.py`)

**`coherence_map(gray)`**: where the texture is made of parallel lines

The **structure tensor** looks at the brightness gradients (the direction in which brightness changes) in a small neighbourhood around each pixel. Its two eigenvalues describe how strong the change is:

- **λ1**: in the main direction,
- **λ2**: in the perpendicular direction.

**Coherence** = (λ1 − λ2) / (λ1 + λ2), a score from 0 to 1:

- **near 1**: the gradients all point the same way, i.e. **parallel striations** (what aperture shear looks like);
- **near 0**: gradients point in all directions, i.e. **grainy texture** (typical breech-face texture).

λ1 + λ2 gives the overall texture strength used to ignore flat areas.

**`find_aperture_shear(gray, cx, cy, r, pin, center, tip))`**: the green mask

1. Search band: the firing pin mark is grown outwards (dilation) and the mark itself removed, giving a ring around the pit, inside the primer. Aperture shear forms at the edge of the firing pin hole, which surrounds the firing pin mark.

2. Opposite the drag: a pixel is kept only if it lies behind the pit relative to the drag direction. This uses the dot product of (pixel − centre) and (tip − centre), which is negative behind the 
centre. Drag and aperture shear are caused by the same movement of the firearm, so the shear forms on the trailing side.

3. Pixels with coherence above 0.45 and above-median texture strength are kept.

4. Clean-up: closing fills small gaps; area opening removes pieces smaller than 0.2% of the primer area (by size rather than thickness, so thin striated bands survive).

5. The largest remaining region is the aperture shear if it covers at least 0.5% of the primer; otherwise no aperture shear is reported.

### 4. Breech-face impression (`breech_face.py`)

**`breech_face_mask(shape, cx, cy, r, purple, light_blue, green)`**: the breech-face impression (red) is the primer face (95% of the radius, skipping the poorly lit rim) **minus** all other regions.

### 5. Output (`main.py`)

**`draw_final(gray, red, green, purple, light_blue, center, tip)`**: the masks are painted in the order required by the brief (red, green, purple, light blue, then the drag arrow), so later regions sit on top. They are blended 50/50 with the original image (output = 0.5 × original + 0.5 × colour) so the marks stay visible, and the original and masked images are placed side by side.

## How to run

```bash
git clone https://github.com/NethanShaik/cartridge-case-masking.git
cd cartridge-case-masking
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python3 main.py
```
Input images are read from `dataset/`. Results are saved to the `output/` directory: one side-by-side image per input. For each image, the script prints whether a drag and an aperture shear were found.

# Assumptions

- Images are 2D microscope photographs of fired cartridge cases (9mm Luger for the main set), taken straight on, with the primer roughly centred and fully visible.
- There is one cartridge case per image.
- The firing pin mark is the darkest large region near the primer centre.
- Firing pin drag appears as a tail extending from the round pit, in the direction where the mark reaches farthest.
- Aperture shear appears as parallel striations around the firing pin mark, on the side opposite the drag.
- The colours and the order of masking follow the reference images and instructions in the brief.

# Edge cases

- **Lighting:** these are 2D photographs, so brightness depends on the lighting as well as the surface. Shadows around the pit can be included in the firing pin mark. NBIDE 059 and 137 appear under both ring light (R) and side light (S) and give the same result in both.
- **Long drag marks:** the firing pin mark is searched within 60% of the primer radius, so drag marks that extend further are only partly covered. A larger search radius covers them but makes the mask leak into the dark ring around the firing pin on other images (e.g. NBIDE R BF 054).
- **Narrow drag marks:** the opening that separates the firing pin mark from the dark ring (55 × 55 kernel) can also remove a very small, narrow drag notch, in which case no drag is detected.
- **Drag direction:** the arrow points to the farthest point of the tail, which can lie near the tail's edge, so the arrow can be slightly tilted (NBIDE S BF 047, S BF 127, Lightstone SW 5-1).
- **No drag found:** aperture shear is normally searched on the side opposite the drag; if no drag is found, the whole band around the firing pin mark is searched.
- **False aperture shear:** strong parallel breech-face marks can look like shear and give small false patches (NBIDE R BF 075).
- **No aperture shear:** many firearms leave none; the code then reports none rather than forcing a mask (e.g. NBIDE R BF 054, R BF 072, TWRBF07-02/04/05).
