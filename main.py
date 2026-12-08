import cv2
import numpy as np
from pathlib import Path
from primer import find_primer
from mask import find_drag, find_pin_mark, split_pin_mark, PURPLE, LIGHT_BLUE, ARROW_BLUE
from shear import  find_aperture_shear, GREEN
from breech_face import breech_face_mask

#Runs the the pipeline on every image in the dataast and saves side by side results to output directory

data = Path("dataset")
output = Path("output")
output.mkdir(parents=True, exist_ok=True)

RED = (0, 0, 255)
alpha = 0.5

#Applies masks in the order and return orginal vs masked side by side
def draw_final(gray, red, green, purple, light_blue, center, tip):
    before = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    overlay = before.copy()
    overlay[red > 0] = RED                                                  # 1. breech-face impression
    overlay[green > 0] = GREEN                                              # 2. aperture sheer
    overlay[purple > 0] = PURPLE                                            # 3. firing pin sheer
    overlay[light_blue > 0] = LIGHT_BLUE                                    # 4. firing pin impression
    after = cv2.addWeighted(before, 1 - alpha, overlay, alpha, 0)
    if tip:                                                                 # 5. firing pin frag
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