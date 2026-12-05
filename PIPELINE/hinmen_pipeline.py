"""HinMen's selected liver tumour segmentation and Random Forest classification pipeline."""

import heapq
from pathlib import Path

import cv2
import joblib
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.feature import graycoprops
from skimage.measure import find_contours, regionprops

MODEL_PATH = Path(__file__).resolve().parents[1] / "MODELS" / "hinmen_rf.joblib"
FEATURE_COLUMNS = (
    "area_mm2", "circularity", "eccentricity", "solidity",
    "mean_gray", "gray_variance", "gray_skewness",
    "glcm_contrast", "glcm_energy", "glcm_correlation",
)
GLCM_LEVELS = 32
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))


def anisotropic_diffusion(image, n_iter=10, kappa=30, gamma=0.15):
    """Function to smooth CT noise while preserving liver and tumour edges."""
    im = image.astype(np.float32)

    for _ in range(n_iter):
        # Calculate 4-directional spatial differences (North, South, East, West).
        delta_n = np.pad(im[:-1, :], ((1, 0), (0, 0)), mode="edge") - im
        delta_s = np.pad(im[1:, :], ((0, 1), (0, 0)), mode="edge") - im
        delta_e = np.pad(im[:, 1:], ((0, 0), (0, 1)), mode="edge") - im
        delta_w = np.pad(im[:, :-1], ((0, 0), (1, 0)), mode="edge") - im

        # Perona-Malik edge-stopping conduction coefficients.
        c_n = np.exp(-(delta_n / kappa) ** 2)
        c_s = np.exp(-(delta_s / kappa) ** 2)
        c_e = np.exp(-(delta_e / kappa) ** 2)
        c_w = np.exp(-(delta_w / kappa) ** 2)

        im += gamma * (c_n * delta_n + c_s * delta_s + c_e * delta_e + c_w * delta_w)

    return np.clip(im, 0, 255).astype(np.uint8)


def estimate_liver_intensity(image):
    """Function to estimate healthy liver grayscale brightness inside the hepatic quadrant."""
    rows, cols = image.shape
    roi = image[int(0.22 * rows):int(0.60 * rows), int(0.14 * cols):int(0.55 * cols)]
    bright = roi[(roi >= 65) & (roi <= 165)]
    return float(np.percentile(bright, 60)) if bright.size >= 200 else 95.0


def enhanced_region_growing(
    image,
    tol=16,
    grad_thresh=28,
    liver_margin=14,
    low_margin=42,
    min_seed_area=120,
    max_seeds=3,
    match_tol=8,
    min_solidity=0.65,
    min_aspect=0.45,
    min_liver_contact=0.30,
):
    """Function to segment liver tumours using edge-aware best-first multi-seed region growing."""
    rows, cols = image.shape

    # Set an adaptive hypodense tumour brightness band relative to this slice's liver level.
    liver_med = estimate_liver_intensity(image)
    grow_hi = max(55.0, liver_med - liver_margin)
    grow_lo = max(35.0, liver_med - low_margin)
    cand_hi = grow_hi - 3.0
    cand_lo = grow_lo + 4.0

    # Compute Sobel gradient magnitude to block growth across tumour boundaries.
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(gx, gy)

    # Search for candidate tumour cores inside the hepatic zone.
    r_min, r_max = int(0.20 * rows), int(0.55 * rows)
    c_min, c_max = int(0.14 * cols), int(0.58 * cols)
    sub = image[r_min:r_max, c_min:c_max]
    sub_grad = grad[r_min:r_max, c_min:c_max]

    candidates = (sub >= cand_lo) & (sub <= cand_hi) & (sub_grad <= grad_thresh)
    if not candidates.any():
        candidates = (sub >= grow_lo) & (sub <= grow_hi)

    num_l, l_im, stats, centroids = cv2.connectedComponentsWithStats(candidates.astype(np.uint8))
    if num_l <= 1:
        return np.zeros_like(image, dtype=bool)

    # Keep candidate cores above the minimum area, ordered largest-first.
    comps = [
        (stats[i, cv2.CC_STAT_AREA], i)
        for i in range(1, num_l)
        if stats[i, cv2.CC_STAT_AREA] >= min_seed_area
    ]
    if not comps:
        largest_idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        comps = [(stats[largest_idx, cv2.CC_STAT_AREA], largest_idx)]
    comps.sort(reverse=True)

    # Slightly wider growth bounds so lesions near the seed-box edge are not clipped.
    gr_min, gr_max = int(0.16 * rows), int(0.60 * rows)
    gc_min, gc_max = int(0.10 * cols), int(0.62 * cols)

    mask = np.zeros_like(image, dtype=bool)
    primary_mean = None
    seeds_used = 0

    for _, idx in comps:
        if seeds_used >= max_seeds:
            break

        # Secondary seeds must match the primary lesion's grayscale level.
        comp_mean = float(sub[l_im == idx].mean())
        if primary_mean is not None and abs(comp_mean - primary_mean) > match_tol:
            continue

        # Place the seed on the interior pixel closest to the component centroid.
        cy, cx = centroids[idx][1], centroids[idx][0]
        ys, xs = np.where(l_im == idx)
        best = np.argmin((ys - cy) ** 2 + (xs - cx) ** 2)
        seed_r = int(ys[best]) + r_min
        seed_c = int(xs[best]) + c_min

        if mask[seed_r, seed_c]:
            continue

        seed_val = float(image[seed_r, seed_c])
        visited = np.zeros_like(image, dtype=bool)
        region = np.zeros_like(image, dtype=bool)
        visited[seed_r, seed_c] = True
        region[seed_r, seed_c] = True
        reg_sum = seed_val
        reg_cnt = 1

        # Best-first priority-queue region growth updating the running intensity mean.
        heap = []
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = seed_r + dr, seed_c + dc
            if gr_min <= nr < gr_max and gc_min <= nc < gc_max and not visited[nr, nc]:
                visited[nr, nc] = True
                val = float(image[nr, nc])
                heapq.heappush(heap, (abs(val - seed_val), nr, nc, val))

        while heap:
            _, r, c, val = heapq.heappop(heap)
            cur_mean = reg_sum / reg_cnt
            if not (grow_lo <= val <= grow_hi and abs(val - cur_mean) <= tol and grad[r, c] <= grad_thresh):
                continue

            region[r, c] = True
            reg_sum += val
            reg_cnt += 1
            new_mean = reg_sum / reg_cnt

            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if gr_min <= nr < gr_max and gc_min <= nc < gc_max and not visited[nr, nc]:
                    visited[nr, nc] = True
                    nval = float(image[nr, nc])
                    heapq.heappush(heap, (abs(nval - new_mean), nr, nc, nval))

        # Screen secondary seeds by border contact, shape compactness, and liver surroundings.
        if primary_mean is not None:
            ry, rx = np.where(region)
            if (
                ry.min() <= gr_min + 1
                or ry.max() >= gr_max - 2
                or rx.min() <= gc_min + 1
                or rx.max() >= gc_max - 2
            ):
                continue
            h = ry.max() - ry.min() + 1
            w = rx.max() - rx.min() + 1
            if min(h, w) / max(h, w) < min_aspect:
                continue
            pts = cv2.findNonZero(region.astype(np.uint8))
            hull_area = cv2.contourArea(cv2.convexHull(pts)) if pts is not None else 0.0
            if hull_area <= 0 or (reg_cnt / hull_area) < min_solidity:
                continue
            ext_vals = []
            for r0, c0 in zip(ry[::3], rx[::3]):
                for dr, dc in ((-5, 0), (5, 0), (0, -5), (0, 5)):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < rows and 0 <= cc < cols and not region[rr, cc]:
                        ext_vals.append(float(image[rr, cc]))
            if ext_vals:
                ev = np.array(ext_vals)
                liver_frac = float(((ev >= liver_med - 10) & (ev <= liver_med + 30)).mean())
                if liver_frac < min_liver_contact:
                    continue

        if primary_mean is None:
            primary_mean = comp_mean
        mask |= region
        seeds_used += 1

    return mask


def refine_mask(mask, closing_se, opening_se, *, return_stages=False):
    """Function to refine a tumour mask with closing, opening, and hole filling."""
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, closing_se)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, opening_se)
    refined = binary_fill_holes(opened)
    if return_stages:
        return closed.astype(bool), opened.astype(bool), refined
    return refined


def shape_features(roi_mask, spacing_mm):
    """Function to measure physical shape descriptors of the final ROI mask."""
    region = regionprops(roi_mask.astype(np.uint8), spacing=spacing_mm)[0]
    contours = find_contours(np.pad(region.image, 1), 0.5, fully_connected="high")
    perimeter_mm = sum(
        np.linalg.norm(np.diff(contour, axis=0) * spacing_mm, axis=1).sum()
        for contour in contours
    )
    return {
        "area_mm2": region.area,
        "circularity": 4 * np.pi * region.area / perimeter_mm**2,
        "eccentricity": region.eccentricity,
        "solidity": region.solidity,
    }


def grayscale_features(gray_image, roi_mask):
    """Function to calculate mean, variance, and skewness inside the ROI mask."""
    values = gray_image[roi_mask].astype(np.float64)
    mean_gray = values.mean()
    centered = values - mean_gray
    variance = np.mean(centered**2)
    skewness = np.mean((centered / np.sqrt(variance)) ** 3) if variance > 0 else 0.0
    return {
        "mean_gray": mean_gray,
        "gray_variance": variance,
        "gray_skewness": skewness,
    }


def masked_glcm(gray, roi_mask, row_offset, col_offset):
    """Function to count neighboring pixel pairs that both lie inside the ROI mask."""
    rows, cols = gray.shape
    source = (
        slice(0, rows - row_offset),
        slice(max(0, -col_offset), min(cols, cols - col_offset)),
    )
    neighbor = (
        slice(row_offset, rows),
        slice(max(0, col_offset), min(cols, cols + col_offset)),
    )
    valid = roi_mask[source] & roi_mask[neighbor]
    pairs = gray[source][valid].astype(np.int32) * GLCM_LEVELS + gray[neighbor][valid]
    counts = np.bincount(pairs, minlength=GLCM_LEVELS**2).reshape(GLCM_LEVELS, GLCM_LEVELS)
    symmetric = counts + counts.T
    total = symmetric.sum()
    if total == 0:
        raise ValueError("The ROI must contain a neighbor pair at each GLCM angle")
    return symmetric / total


def texture_features(gray_image, roi_mask):
    """Function to average GLCM texture features across four directions."""
    gray = gray_image // (256 // GLCM_LEVELS)
    matrices = np.stack(
        [masked_glcm(gray, roi_mask, dr, dc) for dr, dc in GLCM_OFFSETS],
        axis=-1,
    )
    glcms = matrices[:, :, np.newaxis, :]
    return {
        f"glcm_{name}": graycoprops(glcms, name).mean()
        for name in ("contrast", "energy", "correlation")
    }


def extract_roi_features(gray_image, roi_mask, spacing_mm):
    """Function to extract the ten shared features from one final ROI mask."""
    if gray_image.ndim != 2 or gray_image.shape != roi_mask.shape or not roi_mask.any():
        raise ValueError("The ROI mask must be nonempty and match the 2D CT slice")

    row, col = np.nonzero(roi_mask)
    window = (slice(row.min(), row.max() + 1), slice(col.min(), col.max() + 1))
    gray_image = gray_image[window]
    roi_mask = roi_mask[window]
    return {
        **shape_features(roi_mask, spacing_mm),
        **grayscale_features(gray_image, roi_mask),
        **texture_features(gray_image, roi_mask),
    }


def run_pipeline(image, spacing_mm=None):
    """Function to segment one normalized CT slice for liver tumour and classify its ROI."""
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Use a nonempty, normalized 8-bit grayscale CT image")

    # Apply the exact notebook algorithms: Anisotropic Diffusion -> Enhanced RG -> 9x9 Disk Morphology.
    enhanced = anisotropic_diffusion(image)
    raw_mask = enhanced_region_growing(enhanced)
    y, x = np.ogrid[-4:5, -4:5]
    disk_se = (x**2 + y**2 <= 4**2).astype(np.uint8)
    mask = refine_mask(raw_mask, disk_se, disk_se).astype(bool)

    result = {
        "enhanced": enhanced,
        "mask": mask,
        "features": None,
        "prediction": None,
        "status": "Model not ready.",
    }
    if not mask.any():
        result["status"] = "Empty predicted mask. Classification is unavailable."
        return result

    if spacing_mm is None:
        result["status"] = "Classification unavailable: PNG spacing metadata is missing or invalid."
        return result
    spacing = np.asarray(spacing_mm, dtype=float)
    if spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Invalid pixel spacing in the image metadata")

    # Extract the ten shared features from the original normalized CT and final predicted mask.
    try:
        features = extract_roi_features(image, mask, tuple(spacing))
        values = np.array([[features[name] for name in FEATURE_COLUMNS]], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("The ROI produced non-finite features")
        result["features"] = features
    except ValueError as error:
        result["status"] = f"Classification features unavailable: {error}"
        return result

    if not MODEL_PATH.exists():
        return result

    # Load only the exported Random Forest bundle from MODELS/.
    try:
        bundle = joblib.load(MODEL_PATH)
        if tuple(bundle["feature_columns"]) != FEATURE_COLUMNS:
            raise ValueError("Model feature order does not match this pipeline")
        model = bundle["pipeline"]
        if model.n_features_in_ != len(FEATURE_COLUMNS) or set(model.classes_) != {1, 2}:
            raise ValueError("Model must use ten features and both classes 1 and 2")
        result["prediction"] = int(model.predict(values)[0])
        result["status"] = "Classified."
    except Exception as error:
        result["status"] = f"Model unavailable. Export it again: {error}"
    return result
