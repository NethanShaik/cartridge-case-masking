import cv2
import numpy as np
from pathlib import Path
from primer import find_primer
from mask import find_pin_mark, split_pin_mark, find_drag, PURPLE, LIGHT_BLUE, ARROW_BLUE
from shear import find_aperture_shear, GREEN

data = Path("dataset")
output = Path("output")
output.mkdir(parents = True, exist_ok = True)

EDGE_FRAC = 0.95 # skip the outer 5% of the primer (poorly lit rim)

#Return the red mask: the primer face minus purple, light blue and green.
def breech_face_mask(shape, cx, cy, r, purple, light_blue, green):
    red = np.zeros(shape, np.uint8)
    cv2.circle(red, (cx,cy), int(EDGE_FRAC * r), 255, -1)
    red[purple > 0] = 0
    red[light_blue > 0] = 0
    red[green > 0] = 0
    return red