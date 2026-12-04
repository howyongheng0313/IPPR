# CT Segmentation Prototype

## Start the application

- Open a terminal in the `IPPR-main` project folder.
- Use Python 3.11. On the development computer, activate the existing environment:

```bash
conda activate ippr
```

- Install the required packages on first setup:

```bash
python -m pip install -r requirements.txt
```

- Start the application:

```bash
python -m streamlit run main.py
```

- Open the address shown in the terminal, usually **http://localhost:8501**.
- Keep the terminal open while using the app.
- Press **Ctrl+C** in the terminal to stop it.

## Upload and run

1. Select a **Member pipeline**. Entries marked **Pending** cannot run yet.
2. Upload one CT PNG and its matching **Ground truth mask** PNG in **Pair 1**.
3. Select the **True class**: Liver (1) or Liver tumor (2).
4. Click **+ Add pair** to upload another pair. You can add up to 10 pairs.
5. Click **Run all images**.
6. View the original CT, predicted mask and contour overlay for each pair.

## Image requirements

- Use the PNG files exported by the experiment notebook.
- CT images must be normalized 8-bit grayscale images.
- Ground truth masks must have a black background and white target.
- Each CT and mask must have the same size, orientation and target pairing.
- Keep each CT and its answer in the same numbered pair.
- Select the true class of the ROI being evaluated. Do not copy the model's prediction as the answer.
- Pixel spacing is read automatically from the CT PNG. No manual entry is needed.
- Avoid editing or resaving exported PNGs in another program. This may remove the metadata needed for classification.

## Example test pair

Use these files from `yh-dataset` for Yongheng's pipeline:

- CT: `volume-101-z-525.png`
- Ground truth: `segmentation-101-z-525.png`
- True class: **Liver (1)**

The ten reserved pairs use slice numbers **525–534**. Match the slice number in both filenames.

## Results and notices

- **Green contours** show ground truth. **Red contours** show the prediction.
- **Dice** measures segmentation overlap.
- **Accuracy, F1-score and Recall** summarize available classification predictions in the uploaded batch.
- **Pipeline not connected**: choose a connected member or wait for that pipeline to be added.
- **Model not ready**: segmentation and Dice still work; classification is unavailable.
- Missing or invalid PNG spacing metadata also prevents classification. Upload a correctly exported CT PNG.
- If inputs or the model change, click **Run all images** again to refresh the results.
