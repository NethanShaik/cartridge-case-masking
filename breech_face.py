import cv2
import numpy as np
from pathlib import Path
from primer import find_primer
from mask import find_pin_mark, split_pin_mark, find_drag, PURPLE, LIGHT_BLUE, ARROW_BLUE
from shear import find_aperture_shear, GREEN

data = Path("dataset")
output = Path("output")
output.mkdir(parents = True, exist_ok = True)

RED = (0, 0, 255)
EDGE_FRAC = 0.95
alpha = 0.5

def breech_face_mask(shape, cx, cy, r, purple, light_blue, green):
    red = np.zeros(shape, np.uint8)
    cv2.circle(red, (cx,cy), int(EDGE_FRAC * r), 255, -1)
    red[purple > 0] = 0
    red[light_blue > 0] = 0
    red[green > 0] = 0
    return red

def draw_final(gray, red, green, purple, light_blue, center, tip):
    before = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = before.copy()
    overlay[red > 0] = RED
    overlay[green > 0] = GREEN
    overlay[purple > 0] = PURPLE
    overlay[light_blue > 0] = LIGHT_BLUE
    after = cv2.addWeighted(before, 1 - alpha, overlay, alpha, 0)
    if tip:
        cv2.circle(after, center, 15, ARROW_BLUE, 4)
        cv2.arrowedLine(after, center, tip, ARROW_BLUE, 8, tipLength=0.1)
    return np.hstack([before, after])

if __name__ == "__main__":
    for path in sorted(data.glob("*.png")):
        name = path.name
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"{name}: could not read")
            continue

        primer = find_primer(gray)
        if primer is None:
            print(f"{name}: primer not found")
            continue
        cx, cy, r = primer

        pin = find_pin_mark(gray, cx, cy, r)
        if pin is None:
            print(f"{name}: firing pin mark not found")
            continue

        purple, light_blue, center, core_r = split_pin_mark(pin)
        tip = find_drag(light_blue, center, core_r)
        green = find_aperture_shear(gray, cx, cy, r, pin, center, tip)
        red = breech_face_mask(gray.shape, cx, cy, r, purple, light_blue, green)

        result = draw_final(gray, red, green, purple, light_blue, center, tip)
        cv2.imwrite(str(output / name), result)

        print(f"{name}: drag={'yes' if tip else 'no'} "
              f"aperture_shear={'yes' if green.any() else 'no'}")