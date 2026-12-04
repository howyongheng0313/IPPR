"""Image input, overlays and evaluation shared by the prototype."""

from io import BytesIO
import json

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import accuracy_score, f1_score, recall_score


def read_spacing_mm(data):
    """Function to read row and column spacing directly from a CT PNG."""
    with Image.open(BytesIO(data)) as image:
        text = image.info.get("spacing_mm")
    if text is None:
        return None
    try:
        spacing = json.loads(text)
        if not isinstance(spacing, list) or len(spacing) != 2:
            raise ValueError
        if not all(type(value) in (int, float) and np.isfinite(value) and value > 0
                   for value in spacing):
            raise ValueError
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid PNG spacing metadata. Classification is unavailable.") from error
    return tuple(float(value) for value in spacing)


def read_png(data, *, is_mask=False):
    """Function to read a grayscale PNG without resizing or normalizing it."""
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError("Upload a PNG file.")
            # Palette and RGB files are accepted only if they contain grayscale pixels.
            if image.mode in ("P", "RGB", "RGBA", "LA"):
                rgba = np.array(image.convert("RGBA"))
                if not np.all(rgba[:, :, 3] == 255):
                    raise ValueError("Upload an image without transparent pixels.")
                rgb = rgba[:, :, :3]
                if not (np.array_equal(rgb[:, :, 0], rgb[:, :, 1])
                        and np.array_equal(rgb[:, :, 0], rgb[:, :, 2])):
                    raise ValueError("Upload a grayscale image, not a color image or contour screenshot.")
                pixels = rgb[:, :, 0]
            else:
                pixels = np.array(image)
    except (UnidentifiedImageError, OSError) as error:
        raise ValueError("Unable to read this PNG. Check that the file is complete.") from error

    if pixels.ndim != 2 or pixels.size == 0:
        raise ValueError("Upload a nonempty grayscale image.")
    if is_mask:
        if not (np.isin(pixels, [0, 1]).all() or np.isin(pixels, [0, 255]).all()):
            raise ValueError("Ground truth must be binary: black background and white foreground.")
        return pixels > 0
    if pixels.dtype != np.uint8:
        raise ValueError("CT must be a normalized 8-bit PNG (0–255).")
    return pixels


def calculate_dice(prediction, reference):
    """Function to measure foreground overlap between two binary masks."""
    if prediction.shape != reference.shape:
        raise ValueError("CT and ground truth mask must have the same dimensions.")
    total = np.count_nonzero(prediction) + np.count_nonzero(reference)
    return 2 * np.count_nonzero(prediction & reference) / total if total else 1.0


def make_overlay(image, reference, prediction):
    """Function to draw green answer lines and red prediction lines on the CT."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    for mask, color, width in ((reference, (0, 255, 0), 2), (prediction, (255, 0, 0), 1)):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, color, width)
    return overlay


def classification_metrics(results, positive_label):
    """Function to summarize only records with an available prediction."""
    valid = [result for result in results if result["prediction"] is not None]
    if not valid:
        return None
    truth = [result["label"] for result in valid]
    predictions = [result["prediction"] for result in valid]
    return {
        "count": len(valid),
        "accuracy": accuracy_score(truth, predictions),
        "f1": f1_score(truth, predictions, pos_label=positive_label, zero_division=0),
        "recall": recall_score(truth, predictions, pos_label=positive_label, zero_division=0),
        "classes": sorted(set(truth)),
        "positive_predictions": predictions.count(positive_label),
    }
