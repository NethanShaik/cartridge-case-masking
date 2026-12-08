import cv2
import numpy as np
from skimage.feature import structure_tensor, structure_tensor_eigenvalues
from skimage.morphology import area_opening
from mask import kernel

scale = 0.5                 # computer texture on a half-size copy
sigma = 4                   # neighbourhood size for measuring line direction
coh_thresh = 0.45           # minimum coherence
band_frac = 0.45            # search band wodth arpund the firing pin mark
min_area_frac = 0.005       # aperture shear must cover atleast 0.5% of the primer
min_piece_frac = 0.002      # remove pieces smaller thatn 0.2% of the primer
GREEN = (0, 200, 0)

# Per pixel: coherence (0 = grainy, 1 = parallel lines) and texture strength.
# Uses the eigenvalues l1 >= l2 of the structure tensor: coherence = (l1 - l2) / (l1 + l2), strength = l1 + l2.
def coherence_map(gray):
    small = cv2.resize(gray, None, fx=scale, fy = scale, interpolation=cv2.INTER_AREA).astype(float)
    A = structure_tensor(small, sigma=sigma, order="rc")
    l1, l2 = structure_tensor_eigenvalues(A)
    coh = (l1-l2) / (l1 + l2 + 1e-9)
    energy = l1 + l2
    size = (gray.shape[1], gray.shape[0])
    return cv2.resize(coh, size), cv2.resize(energy, size)

# Return the green mask, or an empty mask if no aperture shear is found.
# Search a band around the firing pin mark for high-coherence texture, keeps the largest piece if it is big enough.
def find_aperture_shear(gray, cx, cy, r, pin, center, tip):
    h, w = gray.shape
    coh, energy = coherence_map(gray)

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(2 * band_frac * r) + 1,) * 2)
    zone = cv2.dilate(pin,k) # band around the firing pin mark
    zone[pin>0] = 0
    primer = np.zeros((h, w), np.uint8)
    cv2.circle(primer, (cx, cy), int(0.95 * r), 255, -1)
    zone &= primer

    if tip is not None:
        yy, xx = np.ogrid[:h, :w]
        vx, vy = tip[0] - center[0], tip[1] - center[1]
        behind = ((xx - center[0]) * vx + (yy - center[1]) * vy) < 0 # dot product < 0: behind the pit, opposite the drag

        zone[~behind] = 0

    if not zone.any():
        return np.zeros((h,w), np.uint8)
    
    strong = energy > np.median(energy[zone > 0]) # ignore flat, low-texture areas
    green = ((coh > coh_thresh) & strong & (zone > 0)).astype(np.uint8) * 255
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    green = area_opening(green, area_threshold=int(min_piece_frac * np.pi * (r**2)))  # remove small pieces by size, keep thin bands

    n, labels, stats, _ = cv2.connectedComponentsWithStats(green)
    if n <= 1:
        return np.zeros((h, w), np.uint8)
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[biggest, cv2.CC_STAT_AREA] < min_area_frac * np.pi * (r**2):
        return np.zeros((h,w), np.uint8)
    return (labels == biggest).astype(np.uint8) * 255
