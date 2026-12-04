"""Yongheng's selected image processing and classification pipeline."""

from pathlib import Path

import cv2
import joblib
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.feature import graycoprops
from skimage.filters import sobel, threshold_otsu
from skimage.measure import find_contours, regionprops
from skimage.segmentation import watershed

MODEL_PATH = Path(__file__).resolve().parents[1] / "MODELS" / "yongheng_svm.joblib"
FEATURE_COLUMNS = (
    "area_mm2", "circularity", "eccentricity", "solidity",
    "mean_gray", "gray_variance", "gray_skewness",
    "glcm_contrast", "glcm_energy", "glcm_correlation",
)
GLCM_LEVELS = 32
GLCM_OFFSETS = ((0, 1), (1, 1), (1, 0), (1, -1))

def bilateral(image):
    """Function to reduce noise while keeping image edges clear."""

    return cv2.bilateralFilter(image, d=9, sigmaColor=20, sigmaSpace=75)


def liver_search_region(shape):
    """Function to mark the expected liver sampling area."""
    rows, cols = shape
    seed_region = np.zeros(shape, dtype=bool)

    # Sample the left side of the displayed image, where the liver is expected.
    seed_region[rows - int(0.65 * rows):rows - int(0.43 * rows),
                int(0.14 * cols):int(0.42 * cols)] = True
    return seed_region


def marker_watershed(image, growth_percentile=10, bright_margin=None):
    """Function to separate liver and background using watershed markers."""
    # Check the allowed range for the lower growth percentile.
    if not 0 <= growth_percentile <= 20:
        raise ValueError("Growth percentile must be between 0 and 20")

    # Check that the optional brightness margin is nonnegative.
    if bright_margin is not None and bright_margin < 0:
        raise ValueError("Brightness margin must be nonnegative")

    rows, cols = image.shape
    # Collect foreground brightness samples from the expected liver area.
    seed_region = liver_search_region(image.shape)
    foreground = image > threshold_otsu(image)
    liver_samples = image[seed_region & foreground]
    # Return an empty mask if no samples are available.
    if liver_samples.size == 0:
        return np.zeros(image.shape, dtype=bool)

    # Choose the minimum growth brightness and the liver marker range.
    growth_min, seed_min, seed_max = np.percentile(liver_samples, (growth_percentile, 20, 80))
    # Allow pixels at or above the minimum brightness to participate.
    domain = image >= growth_min
    # Place liver markers inside the sampling area.
    liver_seed = seed_region & (image >= seed_min) & (image <= seed_max)

    # Define an ellipse around the expected liver location.
    y, x = np.ogrid[:rows, :cols]
    ellipse = ((x - 0.31 * cols) / (0.35 * cols))**2 + (
        (y - (rows - 1 - 0.55 * rows)) / (0.44 * rows)
    )**2
    # Place background markers outside the ellipse.
    background_seed = domain & (ellipse > 1)

    # Optionally mark very bright pixels as background.
    if bright_margin is not None:
        bright_threshold = min(255, np.percentile(liver_samples, 95) + bright_margin)
        background_seed |= domain & (image > bright_threshold)

    # Watershed needs both liver and background markers.
    if not liver_seed.any() or not background_seed.any():
        return np.zeros(image.shape, dtype=bool)

    # Use label 1 for background and label 2 for liver.
    markers = np.zeros(image.shape, dtype=np.int32)
    markers[background_seed] = 1
    markers[liver_seed] = 2
    # Use image edges to guide watershed growth.
    gradient = sobel(image.astype(np.float32) / 255)
    regions = watershed(gradient, markers, mask=domain, connectivity=2)
    # Keep only pixels assigned to the liver.
    return regions == 2


def enhanced_marker_watershed(image):
    """Function to include darker liver pixels and mark very bright pixels as background."""

    return marker_watershed(image, growth_percentile=5, bright_margin=40)


def refine_watershed(mask, opening_se, closing_se, *, return_stages=False):
    """Function to refine a mask with opening and closing, with optional stage outputs."""

    # Opening removes small protrusions and some thin connections.
    opened = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, opening_se)

    # Closing fills small gaps and may also change the outer edge.
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, closing_se)

    # Allow closing additions only inside enclosed holes.
    inside = binary_fill_holes(opened)
    refined = closed.astype(bool) & inside
    # Return the intermediate masks when needed for display.
    if return_stages:
        return opened.astype(bool), closed.astype(bool), refined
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
    enhanced = bilateral(image)
    watershed_mask = enhanced_marker_watershed(enhanced)
    cross = cv2.getStructuringElement(cv2.MORPH_CROSS, (7, 7))
    y, x = np.ogrid[-7:8, -7:8]
    disk = (x**2 + y**2 <= 7**2).astype(np.uint8)
    mask = refine_watershed(watershed_mask, cross, disk)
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
