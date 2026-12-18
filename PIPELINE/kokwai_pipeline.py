"""KokWai's Anisotropic Adaptive Local tumour segmentation and Logistic Regression pipeline."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from scipy.ndimage import binary_erosion, binary_fill_holes, gaussian_filter1d
from skimage.feature import graycoprops
from skimage.measure import find_contours, label as label_regions, regionprops

MODEL_PATH = Path(__file__).resolve().parents[1] / "MODELS" / "kokwai_lr.joblib"
FEATURE_COLUMNS = (
    "area_mm2", "circularity", "eccentricity", "solidity",
    "mean_gray", "gray_variance", "gray_skewness",
    "glcm_contrast", "glcm_energy", "glcm_correlation",
)
GLCM_LEVELS = 32
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))


def anisotropic_diffusion(image, n_iter=15, kappa=20, gamma=0.2):
    """Function to smooth a slice with Perona-Malik diffusion while keeping edges."""
    im = image.astype(np.float32)

    for _ in range(n_iter):
        # Differences to the north, south, east, and west neighbors
        padded = np.pad(im, 1, mode="edge")
        differences = (
            padded[:-2, 1:-1] - im,
            padded[2:, 1:-1] - im,
            padded[1:-1, 2:] - im,
            padded[1:-1, :-2] - im,
        )
        # Diffuse strongly in flat tissue and weakly across edges
        im += gamma * sum(d / (1 + (d / kappa) ** 2) for d in differences)

    return np.clip(np.rint(im), 0, 255).astype(np.uint8)


def disk(radius_px):
    """Function to build a circular structuring element."""
    y, x = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    return (x**2 + y**2 <= radius_px**2).astype(np.uint8)


def estimate_liver(image):
    """Function to estimate the liver brightness, liver tissue mask, and search region."""
    # Find the patient's body: the largest bright region after removing thin structures
    body = cv2.morphologyEx((image > 25).astype(np.uint8), cv2.MORPH_OPEN, disk(3))
    count, components, stats, _ = cv2.connectedComponentsWithStats(body, connectivity=4)
    if count < 2:
        raise ValueError("No patient body found in this slice")
    left, top, width, height = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA]), :4]

    # Sample the side of the body where the liver is expected
    sample_area = np.zeros(image.shape, dtype=bool)
    sample_area[top + int(0.30 * height):top + int(0.75 * height),
                left + int(0.08 * width):left + int(0.40 * width)] = True

    # The histogram peak of soft-tissue samples gives the healthy liver level
    smooth = cv2.GaussianBlur(image, (0, 0), 2)
    samples = smooth[sample_area & (smooth >= 65) & (smooth <= 190)]
    histogram = np.bincount(samples, minlength=256).astype(float)
    liver_level = int(np.argmax(gaussian_filter1d(histogram, 3)))

    # Keep pixels near the liver level and disconnect touching organs
    tissue = (smooth >= liver_level - 16) & (smooth <= liver_level + 24)
    tissue[:, left + int(0.75 * width):] = False
    tissue = cv2.morphologyEx(tissue.astype(np.uint8), cv2.MORPH_OPEN, disk(5))

    # Choose the component that covers most of the sampling area
    count, components = cv2.connectedComponents(tissue, connectivity=4)
    overlap = np.bincount(components[sample_area], minlength=count)
    overlap[0] = 0
    if not overlap.any():
        return liver_level, np.zeros(image.shape, dtype=bool), np.zeros(image.shape, dtype=bool)
    liver_tissue = components == np.argmax(overlap)

    # The convex hull also covers dark tumors at the edge of the liver
    hull = np.zeros(image.shape, dtype=np.uint8)
    cv2.fillConvexPoly(hull, cv2.convexHull(cv2.findNonZero(liver_tissue.astype(np.uint8))), 1)
    return liver_level, liver_tissue, hull.astype(bool)


def sobel_magnitude(image):
    """Function to measure edge strength with horizontal and vertical Sobel filters."""
    gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy) / 4


def local_liver_mean(smooth, liver_tissue, liver_level, sigma=25):
    """Function to calculate the local mean brightness using healthy liver pixels only."""
    healthy = (liver_tissue & (smooth > liver_level - 12)).astype(np.float32)
    weights = cv2.GaussianBlur(healthy, (0, 0), sigma)
    totals = cv2.GaussianBlur(smooth * healthy, (0, 0), sigma)
    # Far from any liver pixel, use the overall liver level
    return np.where(weights > 0.02, totals / np.maximum(weights, 1e-6), liver_level)


def score_candidate(region_mask, darkness, liver_tissue, region):
    """Function to score how closely a dark region resembles a liver tumor."""
    # Measure how much of the nearby surroundings is liver tissue
    region_uint8 = region_mask.astype(np.uint8)
    ring = (cv2.dilate(region_uint8, disk(7)) - cv2.dilate(region_uint8, disk(3))) > 0
    contact = liver_tissue[ring].mean() if ring.any() else 0.0
    contrast = darkness[region_mask].mean()
    roundness = np.sqrt(max(1 - region.eccentricity**2, 0))
    return np.sqrt(region.area) * contrast * max(contact - 0.35, 0) * region.solidity**2 * roundness


def enhanced_adaptive_segment(image, offset=6, opening_radii=(3, 6, 9), min_area=100,
                              levels=(0.3, 0.4, 0.5, 0.6), growth_px=2):
    """Function to segment a tumor with a liver-only local threshold guided by Sobel edges."""
    empty = np.zeros(image.shape, dtype=bool)
    liver_level, liver_tissue, search_region = estimate_liver(image)
    if not liver_tissue.any():
        return empty

    # 1. Measure how much darker each pixel is than the surrounding healthy liver
    smooth = cv2.GaussianBlur(image.astype(np.float32), (0, 0), 1.0)
    darkness = local_liver_mean(smooth, liver_tissue, liver_level) - smooth
    # Exclude fat and air, which are much darker than the tumors
    allowed = search_region & (smooth > 0.5 * liver_level)
    dark = (allowed & (darkness > offset)).astype(np.uint8)

    # 2. Build candidates at three opening scales and keep the best score
    best_score, core = 0.0, None
    for radius_px in opening_radii:
        opened = cv2.morphologyEx(dark, cv2.MORPH_OPEN, disk(radius_px))
        regions = label_regions(opened, connectivity=1)
        for region in regionprops(regions):
            if region.area < min_area:
                continue
            region_mask = binary_fill_holes(regions == region.label)
            score = score_candidate(region_mask, darkness, liver_tissue, region)
            if score > best_score:
                best_score, core = score, region_mask
    if core is None:
        return empty

    # 3. Choose the threshold whose outline follows the strongest Sobel edges
    gradient = sobel_magnitude(smooth)
    tumor_darkness = np.percentile(darkness[core], 75)
    nearby = allowed & (cv2.dilate(core.astype(np.uint8), disk(growth_px)) > 0)
    best_edge, best_mask = -1.0, core
    for level in levels:
        regions = label_regions(nearby & (darkness > level * tumor_darkness), connectivity=1)
        overlap = np.bincount(regions[core], minlength=2)
        overlap[0] = 0
        if not overlap.any():
            continue
        mask = regions == np.argmax(overlap)
        edge_strength = gradient[mask & ~binary_erosion(mask)].mean()
        if edge_strength > best_edge:
            best_edge, best_mask = edge_strength, mask
    return best_mask


def refine_mask(mask, opening_se, closing_se, *, return_stages=False):
    """Function to refine a tumor mask with opening, closing, and hole filling."""
    # Opening first: remove narrow leaks and small detached specks
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, opening_se)

    # Closing second: seal small notches along the outline
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, closing_se)

    # Hole filling: ensure a solid tumor interior
    refined = binary_fill_holes(closed)

    if return_stages:
        return opened.astype(bool), closed.astype(bool), refined
    return refined


def shape_features(roi_mask, spacing_mm):
    """Function to measure physical shape descriptors of the final tumor ROI mask."""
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

    # A constant ROI has zero variation and zero skewness
    skewness = np.mean((centered / np.sqrt(variance))**3) if variance > 0 else 0.0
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
    # Quantize normalized 8-bit grayscale image to 32 gray levels
    gray = gray_image // (256 // GLCM_LEVELS)
    matrices = np.stack(
        [masked_glcm(gray, roi_mask, dr, dc) for dr, dc in GLCM_OFFSETS],
        axis=-1,
    )
    glcms = matrices[:, :, np.newaxis, :]  # graycoprops expects distance and angle axes
    return {
        f"glcm_{name}": graycoprops(glcms, name).mean()
        for name in ("contrast", "energy", "correlation")
    }


def extract_roi_features(gray_image, roi_mask, spacing_mm):
    """Function to extract the ten shared features from one final ROI mask."""
    if gray_image.ndim != 2 or gray_image.shape != roi_mask.shape or not roi_mask.any():
        raise ValueError("The ROI mask must be nonempty and match the 2D CT slice")

    # Crop tightly to the ROI bounding box while preserving 2D geometry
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

    # Same steps as kokwai.ipynb: Anisotropic Diffusion -> Enhanced Adaptive Local -> Morphology.
    enhanced = anisotropic_diffusion(image)
    raw_mask = enhanced_adaptive_segment(enhanced)
    mask = refine_mask(raw_mask, disk(5), disk(3)).astype(bool)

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

    # Load only the exported Logistic Regression bundle from MODELS/.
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
