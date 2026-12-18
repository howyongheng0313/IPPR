"""YuHang's selected image processing and classification pipeline."""

import heapq
from pathlib import Path

import cv2
import joblib
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.feature import graycoprops
from skimage.filters import threshold_otsu
from skimage.measure import find_contours, regionprops

MODEL_PATH = Path(__file__).resolve().parents[1] / "MODELS" / "yuhang_knn.joblib"
FEATURE_COLUMNS = (
    "area_mm2", "circularity", "eccentricity", "solidity",
    "mean_gray", "gray_variance", "gray_skewness",
    "glcm_contrast", "glcm_energy", "glcm_correlation",
)
GLCM_LEVELS = 32
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))


def gaussian(image):
    """Function to smooth noise with a 5 x 5 Gaussian kernel."""
    return cv2.GaussianBlur(image, (5, 5), sigmaX=1.0)


def seed_box(shape):
    """Function to mark the expected liver sampling area."""
    rows, cols = shape
    box = np.zeros(shape, dtype=bool)
    box[int(0.35 * rows):int(0.57 * rows), int(0.14 * cols):int(0.42 * cols)] = True
    return box


def liver_intensity_band(image):
    """Function to estimate the slice's liver intensity range from the seed box."""
    samples = image[seed_box(image.shape) & (image > threshold_otsu(image))]
    if samples.size == 0:
        return None
    return np.percentile(samples, (5, 50, 95))


def keep_seed_component(mask, connectivity=4):
    """Function to keep the connected component that overlaps the seed box most."""
    count, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=connectivity)
    if count < 2:
        return np.zeros(mask.shape, dtype=bool)
    overlap = np.bincount(components[seed_box(mask.shape)], minlength=count)
    overlap[0] = 0
    if overlap.max() == 0:
        return np.zeros(mask.shape, dtype=bool)
    return components == overlap.argmax()


def quadtree_split(image, std_threshold=8.0, min_size=4):
    """Function to split the image into homogeneous quadtree leaves."""
    pixels = image.astype(np.float64)
    rows, cols = image.shape
    # Integral images of values and squared values give block statistics in O(1).
    total = np.pad(pixels.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    total_sq = np.pad((pixels**2).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def block_sum(table, y, x, h, w):
        return table[y + h, x + w] - table[y, x + w] - table[y + h, x] + table[y, x]

    leaves = np.zeros(image.shape, dtype=np.int32)
    means, sizes = [], []
    stack = [(0, 0, rows, cols)]
    while stack:
        y, x, h, w = stack.pop()
        n = h * w
        mean = block_sum(total, y, x, h, w) / n
        variance = block_sum(total_sq, y, x, h, w) / n - mean**2
        if variance > std_threshold**2 and h > min_size and w > min_size:
            h2, w2 = h // 2, w // 2
            stack += [(y, x, h2, w2), (y, x + w2, h2, w - w2),
                      (y + h2, x, h - h2, w2), (y + h2, x + w2, h - h2, w - w2)]
        else:
            leaves[y:y + h, x:x + w] = len(means)
            means.append(mean)
            sizes.append(n)
    return leaves, np.array(means), np.array(sizes)


def leaf_neighbours(leaves, count):
    """Function to list the 4-connected neighbouring leaves of each leaf."""
    pairs = np.concatenate([
        np.stack([leaves[:, :-1].ravel(), leaves[:, 1:].ravel()], axis=1),
        np.stack([leaves[:-1, :].ravel(), leaves[1:, :].ravel()], axis=1),
    ])
    pairs = np.unique(np.sort(pairs[pairs[:, 0] != pairs[:, 1]], axis=1), axis=0)
    neighbours = [[] for _ in range(count)]
    for a, b in pairs:
        neighbours[a].append(b)
        neighbours[b].append(a)
    return neighbours


def split_and_merge(image, std_threshold=8.0, min_size=4, merge_tolerance=14):
    """Function to segment the liver by quadtree splitting and seeded leaf merging."""
    band = liver_intensity_band(image)
    if band is None:
        return np.zeros(image.shape, dtype=bool)
    low, median, high = band
    leaves, means, sizes = quadtree_split(image, std_threshold, min_size)
    neighbours = leaf_neighbours(leaves, len(means))

    seeds = [leaf for leaf in np.unique(leaves[seed_box(image.shape)])
             if abs(means[leaf] - median) <= merge_tolerance / 2 and sizes[leaf] >= 16]
    if not seeds:
        return np.zeros(image.shape, dtype=bool)
    in_region = np.zeros(len(means), dtype=bool)
    in_region[seeds] = True
    region_size = sizes[seeds].sum()
    region_sum = (means[seeds] * sizes[seeds]).sum()

    # Best-first merging: the most similar neighbouring leaf is considered first.
    heap = [(abs(means[n] - region_sum / region_size), n)
            for leaf in seeds for n in neighbours[leaf] if not in_region[n]]
    heapq.heapify(heap)
    while heap:
        _, leaf = heapq.heappop(heap)
        if in_region[leaf]:
            continue
        region_mean = region_sum / region_size
        if abs(means[leaf] - region_mean) > merge_tolerance or not low <= means[leaf] <= high:
            continue
        in_region[leaf] = True
        region_size += sizes[leaf]
        region_sum += means[leaf] * sizes[leaf]
        for n in neighbours[leaf]:
            if not in_region[n]:
                heapq.heappush(heap, (abs(means[n] - region_mean), n))
    return binary_fill_holes(keep_seed_component(in_region[leaves]))


def refine_mask(mask, opening_se, closing_se, *, return_stages=False):
    """Function to refine a liver mask with opening, seed selection, closing and hole filling."""
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, opening_se).astype(bool)
    kept = keep_seed_component(opened)
    closed = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_CLOSE, closing_se).astype(bool)
    refined = binary_fill_holes(closed)
    if return_stages:
        return opened, kept, closed, refined
    return refined


def shape_features(roi_mask, spacing_mm):
    """Function to measure the shape of the final liver mask."""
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
    """Function to calculate mean, variance, and skewness inside the liver mask."""
    values = gray_image[roi_mask].astype(np.float64)
    mean_gray = values.mean()
    centered = values - mean_gray
    variance = np.mean(centered**2)

    # A constant ROI has no variation or asymmetry.
    skewness = np.mean((centered / np.sqrt(variance))**3) if variance > 0 else 0.0
    return {
        "mean_gray": mean_gray,
        "gray_variance": variance,
        "gray_skewness": skewness,
    }


def masked_glcm(gray, roi_mask, row_offset, col_offset):
    """Function to count neighboring pixels that are both inside the mask."""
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
    """Function to average texture features across four directions."""
    # Quantize the normalized 8-bit image to 32 gray levels.
    gray = gray_image // (256 // GLCM_LEVELS)
    matrices = np.stack(
        [masked_glcm(gray, roi_mask, dr, dc) for dr, dc in GLCM_OFFSETS],
        axis=-1,
    )
    glcms = matrices[:, :, np.newaxis, :]  # graycoprops expects distance and angle axes.
    return {
        f"glcm_{name}": graycoprops(glcms, name).mean()
        for name in ("contrast", "energy", "correlation")
    }


def extract_roi_features(gray_image, roi_mask, spacing_mm):
    """Function to extract the ten features from one final liver mask."""
    if gray_image.ndim != 2 or gray_image.shape != roi_mask.shape or not roi_mask.any():
        raise ValueError("The ROI mask must be nonempty and match the 2D CT slice")

    # Crop to the ROI's bounding box while keeping the 2D pixel arrangement.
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
    """Function to segment one normalized CT and classify its final ROI."""
    if image.ndim != 2 or image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Use a nonempty, normalized 8-bit grayscale CT image")
    # Keep the selected notebook algorithms and their parameter values.
    enhanced = gaussian(image)
    opening_se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closing_se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    mask = refine_mask(split_and_merge(enhanced), opening_se, closing_se)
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

    # Use dimensions read from the uploaded CT metadata.
    if spacing_mm is None:
        result["status"] = "Classification unavailable: PNG spacing metadata is missing or invalid."
        return result
    spacing = np.asarray(spacing_mm, dtype=float)
    if spacing.shape != (2,) or not np.isfinite(spacing).all() or np.any(spacing <= 0):
        raise ValueError("Invalid pixel spacing in the image metadata")

    # Feature intensities come from the original normalized CT, as in Section 4.2.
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

    # Load only the project's exported model, never an uploaded model file.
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
        # A model problem should not hide an otherwise valid segmentation.
        result["status"] = f"Model unavailable. Export it again: {error}"
    return result
