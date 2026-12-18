"""Streamlit entry point for paired CT uploads and pipeline evaluation."""

import hashlib

import numpy as np
import streamlit as st

from PIPELINE.kokwai_pipeline import MODEL_PATH as KOKWAI_MODEL_PATH, run_pipeline as run_kokwai_pipeline
from PIPELINE.hinmen_pipeline import MODEL_PATH as HINMEN_MODEL_PATH, run_pipeline as run_hinmen_pipeline
from PIPELINE.yongheng_pipeline import MODEL_PATH, run_pipeline
from PIPELINE.yuhang_pipeline import MODEL_PATH as YUHANG_MODEL_PATH, run_pipeline as run_yuhang_pipeline
from prototype_utils import calculate_dice, classification_metrics, make_overlay, read_png, read_spacing_mm

# Replace Pending with the chosen algorithms, then connect the function and model path.
PIPELINES = {
    "Yongheng-Liver (Bilateral -> Watershed -> SVM)": {
        "run": run_pipeline,
        "positive_label": 1,
        "model_path": MODEL_PATH,
    },
    "YuHang-Liver (Gaussian -> Split-and-Merge -> KNN)": {
        "run": run_yuhang_pipeline,
        "positive_label": 1,
        "model_path": YUHANG_MODEL_PATH,
    },
    "HinMen-Liver Tumour (Anisotropic -> Region Growing -> Random Forest)": {
        "run": run_hinmen_pipeline,
        "positive_label": 2,
        "model_path": HINMEN_MODEL_PATH,
    },
    "KokWai-Liver Tumour (Anisotropic -> Adaptive Local -> Logistic Regression)": {
        "run": run_kokwai_pipeline,
        "positive_label": 2,
        "model_path": KOKWAI_MODEL_PATH,
    },
}
CLASS_NAMES = {1: "Liver (1)", 2: "Liver tumor (2)"}
MAX_GROUPS = 10


def add_group():
    """Function to reveal one more upload pair while keeping existing inputs."""
    st.session_state.group_count = min(st.session_state.group_count + 1, MAX_GROUPS)


def upload_group(index):
    """Function to collect and validate one CT, its answer and its metadata."""
    with st.container(border=True):
        st.subheader(f"Pair {index + 1}")
        left, right = st.columns(2)
        ct_file = left.file_uploader("CT slice · PNG", type=["png"], key=f"ct_{index}")
        answer_file = right.file_uploader("Ground truth mask · PNG", type=["png"], key=f"answer_{index}")
        image = reference = None
        spacing = None
        for column, uploaded, is_mask in ((left, ct_file, False), (right, answer_file, True)):
            if uploaded is not None:
                try:
                    pixels = read_png(uploaded.getvalue(), is_mask=is_mask)
                    column.image(pixels.astype(np.uint8) * 255 if is_mask else pixels,
                                 caption=uploaded.name, width=220)
                    if is_mask:
                        reference = pixels
                    else:
                        image = pixels
                        try:
                            spacing = read_spacing_mm(uploaded.getvalue())
                        except ValueError as error:
                            column.warning(str(error))
                except ValueError as error:
                    column.error(str(error))

        label = st.selectbox(
            "True class", [1, 2], index=None, placeholder="Select a class",
            format_func=CLASS_NAMES.get, key=f"label_{index}",
        )
        files_ready = image is not None and reference is not None
        if files_ready and image.shape != reference.shape:
            st.error(f"Image sizes differ: CT {image.shape}, mask {reference.shape}. Upload the matching mask.")
            files_ready = False
        ready = files_ready and label is not None

    # Include contents and metadata so edits cannot reuse stale results.
    signature = (
        tuple((file.name, hashlib.sha256(file.getvalue()).hexdigest()) if file else None
              for file in (ct_file, answer_file)),
        label,
    )
    return {
        "group": index + 1,
        "image": image,
        "reference": reference,
        "ct_name": ct_file.name if ct_file else "",
        "answer_name": answer_file.name if answer_file else "",
        "label": label,
        "spacing": spacing,
        "files_ready": files_ready,
        "ready": ready,
        "signature": signature,
    }


def run_batch(groups, pipeline):
    """Function to process each upload pair without passing answers to the model."""
    results = []
    progress = st.progress(0, text="Processing images...")
    for index, group in enumerate(groups):
        try:
            output = pipeline(group["image"], spacing_mm=group["spacing"])
            mask = output["mask"]
            if mask.shape != group["image"].shape or mask.dtype != bool:
                raise ValueError("Pipeline must return a boolean mask matching the CT size")
            results.append({
                **group, **output,
                "dice": calculate_dice(mask, group["reference"]),
                "overlay": make_overlay(group["image"], group["reference"], mask),
                "error": None,
            })
        except Exception as error:
            # Report a failed group while allowing the remaining pairs to finish.
            results.append({**group, "prediction": None, "error": str(error)})
        progress.progress((index + 1) / len(groups), text=f"Processed {index + 1} / {len(groups)} pairs")
    progress.empty()
    return results


def show_results(results, positive_label):
    """Function to display paired images, per-image Dice and batch classification scores."""
    st.header("Batch results")
    st.caption(f"Positive class: {CLASS_NAMES[positive_label]}")
    completed = [row for row in results if row["error"] is None]
    metrics = classification_metrics(results, positive_label)
    cards = st.columns(4)
    cards[0].metric("Mean Dice", f"{np.mean([row['dice'] for row in completed]):.4f}" if completed else "—")
    for card, title, key in zip(cards[1:], ("Accuracy", "F1-score", "Recall"), ("accuracy", "f1", "recall")):
        card.metric(title, f"{metrics[key]:.4f}" if metrics else "—")
    count = metrics["count"] if metrics else 0
    st.caption(f"Segmented: {len(completed)} / {len(results)} · Classified: {count} / {len(results)}")
    if metrics is None:
        st.info("Classification metrics are unavailable. See each pair for details.")
    elif len(metrics["classes"]) < 2:
        st.warning(f"This batch only evaluates {CLASS_NAMES[metrics['classes'][0]]}.")
    if metrics and (positive_label not in metrics["classes"] or not metrics["positive_predictions"]):
        st.caption("No true positive-class records or positive predictions. Undefined F1 / Recall is reported as 0.")

    st.dataframe([
        {"Group": row["group"], "CT": row["ct_name"], "Ground truth": row["answer_name"],
         "Dice": round(row["dice"], 4) if row["error"] is None else None,
         "True class": CLASS_NAMES[row["label"]],
         "Prediction": CLASS_NAMES.get(row["prediction"], "Unavailable"),
         "Status": row["error"] or row["status"]}
        for row in results
    ], hide_index=True)

    for row in results:
        st.subheader(f"Pair {row['group']} · {row['ct_name']}")
        if row["error"] is not None:
            st.error(f"Processing failed: {row['error']}")
            continue
        columns = st.columns(3)
        for column, image, title in zip(
            columns, (row["image"], row["mask"].astype(np.uint8) * 255, row["overlay"]),
            ("Original CT", "Segmented Mask", "Original with Mask Lines"),
        ):
            column.image(image, caption=title, width="stretch")
        st.caption("Green = Ground truth · Red = Prediction")
        st.write(f"Dice: **{row['dice']:.4f}** · True class: {CLASS_NAMES[row['label']]} · "
                 f"Prediction: {CLASS_NAMES.get(row['prediction'], 'Unavailable')}")
        if row["prediction"] is None:
            st.info(row["status"])


def main():
    """Function to build the upload page and keep batch results across reruns."""
    st.set_page_config(page_title="CT Segmentation Prototype", page_icon="🩻", layout="wide")
    st.title("CT Segmentation Prototype")
    st.write("Upload up to 10 CT and ground truth pairs, then run the selected pipeline.")
    selected = st.selectbox("Member pipeline", list(PIPELINES), key="selected_pipeline")
    config = PIPELINES[selected]
    connected = config["run"] is not None
    st.caption("CT: normalized 8-bit grayscale PNG. Ground truth: a matching black-and-white mask.")
    if not connected:
        st.info("Pipeline not connected.")
    elif config["model_path"] is None or not config["model_path"].exists():
        st.info("Model not ready. Segmentation and Dice are available.")
    st.session_state.setdefault("group_count", 1)
    groups = [upload_group(index) for index in range(st.session_state.group_count)]
    left, right = st.columns([1, 3])
    left.button("+ Add pair", on_click=add_group,
                disabled=len(groups) >= MAX_GROUPS or not groups[-1]["files_ready"], key="add_group")
    right.caption(f"{len(groups)} / {MAX_GROUPS} pairs" + (" · Limit reached" if len(groups) == MAX_GROUPS else ""))

    model_path = config["model_path"]
    model_version = model_path.stat().st_mtime_ns if model_path is not None and model_path.exists() else None
    signature = ("png-metadata-v3", selected, model_version, tuple(group["signature"] for group in groups))
    if st.button("Run all images", type="primary",
                 disabled=not connected or not all(group["ready"] for group in groups)):
        st.session_state.batch_results = run_batch(groups, config["run"])
        st.session_state.result_signature = signature

    if connected and "batch_results" in st.session_state:
        if st.session_state.result_signature != signature:
            st.warning("Inputs or model changed. Run all images again to refresh the results.")
        else:
            show_results(st.session_state.batch_results, config["positive_label"])


if __name__ == "__main__":
    main()
