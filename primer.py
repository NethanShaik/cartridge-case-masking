import cv2
import numpy as np

# Average brightness of the ring between redius r1 and r2 around (cx, cy)
def ring_mean(img, cx, cy, r1, r2):
    yy, xx = np.ogrid[:img.shape[0], :img.shape[1]]
    d = (xx - cx) ** 2 + (yy - cy) ** 2 # squared distance of every pixel from the centre
    m = (d >= r1 **2) & (d <= r2 ** 2)
    return img[m].mean() if m.any() else 0

# Returns the primer circle (cx, cy, r) in full -size pixels or None
# Hough circles give candidates: the primer is the one near the image center that is bright just inside its edge and dark just outside it
def find_primer(gray):
    h, w = gray.shape
    scale = 800/w
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation = cv2.INTER_AREA)
    small = cv2.medianBlur(small,7)      # remove speckle, keep the primer edge sharp
    s = min(small.shape)

    circles = cv2.HoughCircles(small, cv2.HOUGH_GRADIENT, dp=1.5, minDist=5, param1=80, param2=25, minRadius=int(0.30 * s), maxRadius=int(0.45 * s))
    if circles is None:
        return None
    
    best, best_score = None, -1e9
    for cx, cy, r in circles [0][:40]:
        if np.hypot(cx - small.shape[1] / 2, cy - small.shape[0] / 2) > 0.15 * s:       # must be near the image centre
            continue

        inside = ring_mean(small, cx, cy, 0.88 * r, 0.97 * r)
        outside = ring_mean(small, cx, cy, 1.03 * r, 1.12 * r)
        score = inside - outside                                    # bright primer face vs dark gap around it
        if score > best_score:
            best, best_score = (cx, cy, r), score

    if best is None:
        return None
        
    cx, cy, r = np.array(best) / scale           # back to full-size coordinates
    return int(cx), int(cy), int(r)