# Cartridge Case Masking
Computer Vision Pipeline that masks breech-face impression, aperture shear, firing pin shear, firing pin impression and drag.

# Dataset
All Images are selected from the NIST Ballistics Toolmark Research Database (NBTRD), an open-access research database of bullet and cartridge case toolmark data.

The images are 2D reflectance microscope photos (2592 × 1944 px), centred on the primer.

| File prefix | NBTRD study | Firearm |
|---|---|---|
| `NBIDE R BF`, `NBIDE S BF` | NBIDE | Ruger (R) and Sig Sauer (S), 9mm |
| `CWRBF` | Cary Persistence | Ruger P89, 9mm |
| `TWRBF` | Weller (2012) P95 | Ruger P95DC, 9mm |
| `Lightstone SW ` | Lightstone (2010) S&W Sigma | Smith & Wesson 40VE (Sigma), .40 S&W |

Source: https://tsapps.nist.gov/NRBTD/

# Approach

A rule-based computer vision pipeline using OpenCV is used for masking the regions of breech-face impression, aperture shear, firing pin shear, firing pin impression and drag.

Regions are detected in dependency order (the aperture shear search needs the firing
pin mark and drag direction first), and painted in the order given in the brief.

All sizes are relative to the primer radius, so the method works at different zoom levels.

# Method in detail

### 1. Primer Detection (`primer.py`)

**`find_primer(gray)`**

1. The image is shrunk to 800 px wide and smoothed with a median blur, which replaces each pixel with the middle value of its neighbours. This allows us to remove the speckle from scrateches and flare but keeps sharp edges such as the primer rim.

2. The Hough Circle transform finds candidare circles. The edge pixels vote for the centres of circles they could lie on, and centers with many votes become candidates. Onlt radii between 30% and 45% of the image height are allowed, so the small firing pin ring and the large outer case ring are skipped/

3. The primer is the candidate that is:

    - near the image center
    -  bright just inside its edge and dark just outside it (i.e, the primer face against the dark gap around it). This is measureg with the ring_mean: the average brighness of a thin ring, usin geach pixel's distance from the center:

    d² = (x − cx)² + (y − cy)² (Pythogaras Theorem)

### 2. Firing Pin Mark, Firing Pin Sheer, Firing Pin Impresion and Drag (`mask.py`)

**`firing_pin_mark(gray, cx, cy, r)`**: the whole dark firing pin mark

1. Gaussian Blur smooths the grainy surface.

2. The search is limited to a circle covering 60% of the primer radius, because the firing pin strikes near the center.

3. Otsu's method picks the brightness threshold automatically. It tries every cut-off  area and keeps the one that best seperates the pixels into a dark group and a light group. The darker pixels form the firing pin mark

4. Morphological Opening (erosion, then dilation) with a large kernel removes specks and cuts thin bridges between the pit and the dark ring around it.

5. Conected compontents split the dark pixels into blobs, the largest blob closest to the primer center is kept and holes (brigh reflections inside the pit) are filled.

**`split_pin_mark(pin)`**: purple (round pit) and light blue (tail)

1. The distance transform gives each pixel's distance to the edge od the mark. THe pixel farthest from any edge is the center od the pit

2. Radial profile: The code records how far the mark reaches from the center. The angle of each pixel is found with arctan2.

3. The median od these 72 distances is the pits normal radius. The drag tail pnly affects a few directions, so the median ignores it.

4. Purple (firing pin shear) is the circle with that radius. The light blue (firing pin impression) is whatever sticks out beyond it, cleaned with a small opening so that the tail remains.

**`find_drag(light_blue, center, core_r)`**: the drag arrow

The tip of the arrow is the light-blue pixel that is farthest from the pit centre. It is only accepted as drag if it reaches at least 15% beyond the pit radius; otherwise the mark is considered round.

3. Aperture Shear (`shear.py`)

**`coherence_map(gray)`**: where the texture is made of parallel lines

The **structure tensor** looks at the brightness gradients (the direction in which brightness changes) in a small neighbourhood around each pixel. Its two eigenvalues describe how strong the change is:

- **λ1**: in the main direction,
- **λ2**: in the perpendicular direction.

**Coherence** = (λ1 − λ2) / (λ1 + λ2), a score from 0 to 1:

- **near 1**: the gradients all point the same way, i.e. **parallel striations** (what aperture shear looks like);
- **near 0**: gradients point in all directions, i.e. **grainy texture** (typical breech-face texture).

λ1 + λ2 gives the overall texture strength* used to ignore flat areas.

**`find_aperture_shear(...)`**: the green mask

1. Search band: the firing pin mark is grown outwards (dilation) and the mark itself removed, giving a ring around the pit, inside the primer. Aperture shear forms at the edge of the firing pin hole, which surrounds the firing pin mark.

2. Opposite the drag: a pixel is kept only if it lies behind the pit relative to the drag direction. This uses the dot product of (pixel − centre) and (tip − centre), which is negative behind the 
centre. Drag and aperture shear are caused by the same movement of the firearm, so the shear forms on the trailing side.

3. Pixels with coherence above 0.45 and above-median texture strength are kept.

4. Clean-up: closing fills small gaps; area opening removes pieces smaller than 0.2% of the primer area (by size rather than thickness, so thin striated bands survive).

5. The largest remaining region is the aperture shear if it covers at least 1% of the primer; otherwise no aperture shear is reported.

### 4. Breech-face impression

**`breech_face_mask(...)`**: the breech-face impression (red) is the primer face (95% of the radius, skipping the poorly lit rim) **minus** all other regions.

### 5. Output (`main.py`)

**`draw_final(...)`**: the masks are painted in the order required by the brief (red, green, purple, light blue, then the drag arrow), so later regions sit on top. They are blended 50/50 with the original image (output = 0.5 × original + 0.5 × colour) so the marks stay visible, and the original and masked images are placed side by side.

## How to run

```
pip install -r requirements.txt
python3 main.py
```


Results are saved to output: one side-by-side image per input.

