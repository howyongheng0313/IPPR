# Prototype Plan and Team Integration Guide

## 1. Purpose

- Build one Streamlit application for the team.
- Use `main.py` as the entry point.
- Let the user select a member's pipeline.
- Process 1–10 paired CT images and ground truth masks in one batch.
- Use English for all interface text, comments, docstrings and status messages.
- Keep instructions short. Do not add technical details to the interface unless users need them.
- Keep each member's selected algorithms consistent with their experiment notebook.

## 2. Members and Current Status

| Member | Segmentation target | Positive class | Current dropdown entry | Status |
|---|---|---:|---|---|
| Yongheng | Liver | 1 | Yongheng-Liver (Bilateral -> Watershed -> SVM) | Pipeline connected |
| YuHang | Liver | 1 | YuHang-Liver (Pending) | Not connected |
| HinMen | Liver tumour | 2 | HinMen-Liver Tumour (Pending) | Not connected |
| KokWai | Liver tumour | 2 | KokWai-Liver Tumour (Pending) | Not connected |

- Use this dropdown format: `Name-Target (Filter -> Segmentation -> Classifier)`.
- Replace `Pending` with the member's actual algorithms when connecting the pipeline.
- Do not assume that teammates use Yongheng's algorithms.
- A pending entry must show `Pipeline not connected` and disable **Run all images**.
- A connected pipeline may perform segmentation before its classification model is ready.
- A model file is available only after successful training and export.

## 3. Files and Ownership

```text
IPPR-main/
├── EXPERIMENT/          # One experiment notebook per member
├── PIPELINE/            # One Python pipeline per member
├── MODELS/              # Exported classifiers and fitted scalers
├── main.py              # Shared Streamlit interface and pipeline registry
├── prototype_utils.py   # Shared PNG reader, overlays and evaluation
├── feature.csv          # Shared training feature records
├── requirements.txt     # Tested dependency versions
├── tests/               # Local development checks; excluded from GitHub
├── raw-nii/             # Original experiment data
├── yh-dataset/          # Yongheng's exported CT and ground truth PNGs
├── README.md            # User instructions
└── prototype_plan.md    # This team integration guide
```

- Use separate files, such as `yuhang.ipynb`, `yuhang_pipeline.py` and `yuhang_svm.joblib`.
- Keep another member's algorithms, notebook, model and exports unchanged.
- Resolve pipeline and model paths from the project location. Do not hardcode a personal desktop path.
- Keep the shared CSV in the project root.
- Use simple `"""Function to ..."""` docstrings for functions and `#` comments for ordinary code.
- Do not add an empty or fake implementation to make a pending pipeline appear ready.

## 4. Input Images and PNG Export

### Required inputs for each pair

- One normalized 8-bit grayscale CT PNG, with values from 0 to 255.
- One matching binary ground truth PNG: black background and white target.
- One true classification label, selected by the user.
- No manual pixel-spacing fields.

### Export requirements

- Export the selected CT slice and its ground truth at the same size and orientation.
- Use the member's established grayscale normalization. Do not normalize the exported image again in the prototype.
- Preserve the orientation expected by the selected segmentation algorithm.
- Read physical spacing from the original NIfTI header during export.
- Write a PNG text field named `spacing_mm` using `PIL.PngImagePlugin.PngInfo`.
- Store a JSON array in `[row_spacing_mm, column_spacing_mm]` order.
- Store the actual values in millimeters. Do not assume a default spacing.
- Adjust the row/column order to match any transpose used during export.
- Yongheng's export uses `header.get_zooms()[:2][::-1]` because the slice is transposed. Do not copy this reversal if a teammate uses a different transformation.
- Include the field in both the CT and ground truth PNGs. The prototype reads spacing only from the CT.
- See the export cell in `EXPERIMENT/yongheng.ipynb` for the working implementation.
- The prototype must read metadata directly from the uploaded PNG. It must not depend on the original NIfTI, the filename or a local image lookup.
- Missing or invalid spacing must not stop segmentation and Dice. Mark classification unavailable when its required physical features cannot be calculated.

### Target and label definitions

- `class_label=1`: a liver ROI record.
- `class_label=2`: a liver tumour ROI record.
- Labels describe the ROI used for feature extraction. They do not simply describe whether the full CT contains a tumour.
- Yongheng's whole-liver ground truth includes liver tissue and tumour pixels.
- A tumour pipeline needs a tumour-specific ground truth mask. Do not reuse a whole-liver mask as a tumour answer.
- Ground truth masks and true labels are for evaluation only. Never pass them into segmentation, feature extraction or prediction.

## 5. Shared Feature File

- Append feature records to the existing `feature.csv`. Do not overwrite other members' records.
- Use the exact header and column order below:

```csv
volume,z,class_label,area_mm2,circularity,eccentricity,solidity,mean_gray,gray_variance,gray_skewness,glcm_contrast,glcm_energy,glcm_correlation
```

- Keep `volume`, `z` and `class_label` as metadata and target columns. Do not use them as model input features.
- Each row represents one ROI used by the experiment.
- Reuse the existing `append_feature_rows` behavior: skip an identical full row on repeated runs.
- Do not deduplicate by `volume` and `z` alone. The same slice may contain different target ROIs.
- Merge teammates' records into the shared file before training. Having four separate local CSVs does not automatically combine them.
- Use the same feature definitions, order and units across all members.
- Keep prototype test images out of the training feature file.
- For Yongheng, the existing split is 40 feature-extraction slices and 10 reserved prototype slices.

### Ten features

| Feature | Definition or unit |
|---|---|
| `area_mm2` | ROI area in square millimeters |
| `circularity` | `4 * pi * area / perimeter^2`, using physical dimensions |
| `eccentricity` | ROI eccentricity |
| `solidity` | ROI solidity |
| `mean_gray` | Mean intensity inside the ROI |
| `gray_variance` | Intensity variance inside the ROI |
| `gray_skewness` | Intensity skewness inside the ROI |
| `glcm_contrast` | Mean GLCM contrast across four directions |
| `glcm_energy` | Mean GLCM energy across four directions |
| `glcm_correlation` | Mean GLCM correlation across four directions |

- Use the original normalized CT intensities and the final predicted ROI mask, as in Section 4.2.
- Use the shared feature functions in `PIPELINE/yongheng_pipeline.py` as the reference implementation.
- GLCM uses 32 gray levels, one-pixel offsets at 0, 45, 90 and 135 degrees, symmetric normalized matrices, and only pixel pairs inside the ROI.
- Do not silently change feature calculations when connecting a pipeline. Training and prediction must use the same definitions.

## 6. Training and Model Export

- Train the classifier in the experiment notebook, not in the prototype.
- Read the latest shared CSV before training.
- Reserve 30% of the records for final testing. Use 70% for training and model selection.
- Use stratified record-level splitting with `random_state=42`. Do not group by patient, as requested for this assignment.
- Run five-fold stratified cross-validation only on the 70% training subset.
- Require at least five training records in each class. Display a pending message if this is not possible.
- Keep `StandardScaler` and SVM in one scikit-learn `Pipeline`.
- Fit the scaler separately inside each training fold. Do not fit it on all CSV records before splitting.
- Select SVM parameters using mean validation F1 for the member's positive class.
- Refit the selected pipeline on the full 70% training subset.
- Evaluate it on the reserved 30% test subset. Do not use this test set for parameter selection.
- Report the notebook's confusion matrix, accuracy, sensitivity, specificity and F1 separately from prototype batch results.
- Export the fitted scaler and SVM together. Do not refit on the test set during export.
- Keep the same dependency versions for model export and loading.

### Model file format

- Use the same bundle structure as Yongheng's Section 4.5:

```python
joblib.dump(
    {"pipeline": best_svm, "feature_columns": FEATURE_COLUMNS},
    model_path,
)
```

- `best_svm` must be the fitted scaler/SVM pipeline.
- `FEATURE_COLUMNS` must contain the ten feature names in the agreed order.
- Save to `MODELS/<member>_svm.joblib`.
- Export only after training succeeds. Do not create a placeholder model.
- The prototype loads only team-exported model files. Users upload PNGs, not models.
- Uploading images must not retrain a classifier or append records to `feature.csv`.

## 7. Pipeline Interface

### Function

```python
def run_pipeline(image, spacing_mm=None):
    """Function to process one CT and classify its final ROI."""
```

- `image`: a two-dimensional `numpy.uint8` array from the uploaded CT.
- `spacing_mm`: a `(row, column)` tuple from the CT metadata, or `None`.
- Do not ask the user for spacing.
- Do not require the original NIfTI during prediction.

### Processing order

1. Apply the selected Phase 1 enhancement.
2. Apply the selected Phase 2 segmentation and final morphology.
3. Extract the ten features from the final predicted mask and original normalized CT.
4. Load the saved scaler/SVM pipeline.
5. Predict class 1 or 2.
6. Return the fields below.

### Required return fields

| Key | Required value |
|---|---|
| `enhanced` | Enhanced grayscale image |
| `mask` | Boolean array with the same shape as the input CT |
| `features` | Feature dictionary, or `None` if unavailable |
| `prediction` | Integer `1` or `2`, or `None` if unavailable |
| `status` | Short English status message |

- Return a valid segmentation even when the model is missing.
- For an empty mask or unusable features, set `prediction=None` and explain the reason.
- Do not invent feature values or predictions.
- Keep enhancement, segmentation and feature extraction consistent with the notebook.
- Yongheng's selected flow is Bilateral, enhanced marker-controlled Watershed, final morphology and SVM. Teammates use their own confirmed methods.

### Connect to the dropdown

- Import the member's `run_pipeline` function and model path in `main.py`. Use aliases to avoid name conflicts.
- Update the member's existing entry in `PIPELINES`.
- Set `run` to the imported function, not a filename string.
- Set `model_path` to a `pathlib.Path` for that member's model file.
- Set `positive_label` to `1` for liver or `2` for liver tumour.
- Replace `Pending` in the display name with the actual algorithm flow.
- Preserve the other members' entries and the shared upload behavior.

## 8. Upload Interface and Results

### Upload behavior

- Show one pair by default, with separate CT and ground truth upload boxes.
- Show a true-class selector for each pair. Do not infer the answer from the selected member.
- Show filenames and previews.
- Place **+ Add pair** below the last pair, on the left.
- Enable it when the last pair has valid, matching-size images.
- Add one pair at a time and preserve existing uploads and labels.
- Allow up to 10 pairs. Disable the add button at the limit.
- Bind files by pair number, not filename or upload order.
- Enable **Run all images** only when every pair has valid images and a true label, and the selected pipeline is connected.
- Show input errors within the affected pair. Do not resize or rotate a mask to hide a mismatch.
- Hide outdated results when inputs, labels, the selected member or the model change. Require a new run.
- Do not show another member's results while a pending pipeline is selected.
- Report a failed pair and continue processing the remaining pairs.

### Display each pair in three columns

| Original CT | Segmented Mask | Original with Mask Lines |
|---|---|---|
| Uploaded CT | White predicted foreground on black | Original CT with green ground truth and red prediction contours |

- Show each pair's Dice, true class, prediction and any unavailable reason.
- Keep results in upload-pair order.
- Show a batch table with filenames and results.

### Batch metrics

- Dice compares the predicted segmentation with the ground truth mask.
- Show per-image Dice and mean Dice over successful segmentations.
- If both masks are empty, Dice is 1. If only one is empty, Dice is 0.
- Accuracy, F1 and Recall compare predicted classes with user-provided true classes.
- Calculate classification metrics only for available predictions.
- Display valid segmentation and classification counts, such as `8 / 10`.
- Show the selected positive class.
- Use `zero_division=0` for undefined F1 or Recall and explain the missing class or predictions.
- Show unavailable metrics as unavailable, not as zero scores.
- A one-class batch evaluates only that class. Do not claim performance on the absent class.
- Label these results **Batch results**. Keep them separate from the notebook's 30% test-set scores.

## 9. Remaining Multi-target Integration

- The current app runs one selected member's pipeline and displays one target.
- The assignment also requires separate target views and a combined contour view on the same CT.
- Complete this after the liver and tumour pipelines are available.
- Provide matching ground truth for each target before evaluating or combining their results.
- Do not treat different CT pairs as different targets of the same image.
- Do not reuse one target's binary answer as another target's answer.
- The current two-upload-box layout supports one target per pair. A multi-target input design is still needed for the combined view.
- Do not mark the combined view as complete until it is implemented and checked.

## 10. Checklist for Each Teammate and Their AI

1. Read this guide and inspect the existing shared code before editing.
2. Keep the member's notebook in `EXPERIMENT` and confirm its final algorithms.
3. Export matching CT and target masks with correct `spacing_mm` metadata.
4. Append compatible feature records to the shared CSV without duplicating identical rows.
5. Train, evaluate and export the member's scaler/SVM bundle when both classes are ready.
6. Build `PIPELINE/<member>_pipeline.py` using the required function and result fields.
7. Update only the member's dropdown entry and required imports in `main.py`.
8. Compare notebook and prototype masks and features on the same exported images.
9. Check metadata reading, missing-model behavior and empty-mask behavior.
10. Check that selecting the member runs their pipeline and loads their model.
11. Run relevant checks and verify the interface in a browser.
12. Report completed work and any remaining data or integration needs.

- The `tests/` folder is kept locally and is excluded from GitHub. It is not required to run the app.
- If the local test files are available, run `python -m unittest discover -s tests -v`.
- Current checks cover PNG metadata, paired uploads, stale results, metrics, model loading and Yongheng's notebook parity.
- Dataset-dependent checks require local CT files. Passing them does not validate an unconnected teammate's algorithms.
- Use temporary synthetic data only for code checks. Do not save synthetic model scores as experiment results.
