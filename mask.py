import cv2
import numpy as np

search_frac = 0.6
min_area_frac = 0.02
tail_min_frac = 0.15
tail_angle = 35
purple_scale = 0.85
n_bins = 72
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15,15))
open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (55,55))
tail_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27,27))

PURPLE = (200,0,200)
LIGHT_BLUE = (255, 200, 100)
ARROW_BLUE = (255, 0, 0)

def find_pin_mark(gray, cx, cy, r):
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (0,0), 5)

    search = np.zeros((h,w), np.uint8)
    cv2.circle(search, (cx, cy), int(search_frac * r), 255, -1)

    vals = blur[search > 0].reshape(-1,1)
    t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    dark = ((blur < t) & (search > 0)).astype(np.uint8) * 255
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, open_kernel)

    n, labels, stats, centroid = cv2.connectedComponentsWithStats(dark)
    best, best_d = None, 1e9
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area_frac * np.pi * (r**2):
            continue
        d = np.hypot(centroid[i][0] - cx, centroid[i][1] - cy)
        if d < best_d:
            best, best_d = i, d
    if best is None:
        return None
    pin = (labels == best).astype(np.uint8) * 255

    contours, _ = cv2.findContours(pin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(pin)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return cv2.morphologyEx(filled, cv2.MORPH_CLOSE, kernel)

def split_pin_mark(pin):                                              
    dist = cv2.distanceTransform(pin, cv2.DIST_L2, 5)
    _, pr, _, center = cv2.minMaxLoc(dist)

    ys, xs = np.nonzero(pin)
    ang = np.arctan2(ys - center[1], xs - center[0])
    rad = np.hypot(xs - center[0], ys - center[1])
    bins = ((ang + np.pi) / (2 * np.pi) * n_bins).astype(int) % n_bins
    extent = np.zeros(n_bins)
    np.maximum.at(extent, bins, rad)
    core_r = np.median(extent)

    purple = np.zeros_like(pin)
    cv2.circle(purple, center, int(core_r * purple_scale), 255, -1)
    purple &= pin

    light_blue = cv2.subtract(pin, purple)
    drag_ang = (np.argmax(extent) + 0.5) / n_bins * 2 * np.pi - np.pi
    h, w = pin.shape
    yy, xx = np.mgrid[:h, :w]
    pixel_ang = np.arctan2(yy - center[1], xx - center[0])          
    diff = np.abs((pixel_ang - drag_ang + np.pi) % (2 * np.pi) - np.pi) 
    light_blue[diff > np.radians(tail_angle)] = 0
    light_blue = cv2.morphologyEx(light_blue, cv2.MORPH_OPEN, tail_kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(light_blue)
    if n > 1:
        biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        light_blue = (labels == biggest).astype(np.uint8) * 255
    return purple, light_blue, center, core_r

def find_drag(light_blue, center, pr):
    ys, xs = np.nonzero(light_blue)
    if len(xs) == 0:
        return None
    d = np.hypot(xs - center[0], ys - center[1])
    i = d.argmax()
    if d[i] < pr * (1 + tail_min_frac):
        return None
    return int(xs[i]), int(ys[i])
