# AI-Based Brain Tumor Classification from MRI Scans Using Deep Learning

Educational PyTorch prototype for 4-class brain MRI slice classification (`glioma`, `meningioma`, `notumor`, `pituitary`), comparing a CNN trained from scratch against pretrained `EfficientNet-B0` transfer learning with Grad-CAM explainability.

> **Disclaimer:** This project is an educational prototype only and is **not** a medical or diagnostic tool.

## Project Structure

- `src/config.py` — Paths, class labels, hyperparameters, and seed/device utilities.
- `src/data.py` — Kaggle dataset loader (`masoudnickparvar/brain-tumor-mri-dataset`), MD5 + dHash duplicate/cross-split leakage detector, stratified train/val split, and image augmentations.
- `src/models.py` — `ScratchCNN` baseline and pretrained `EfficientNet-B0` with two-stage fine-tuning.
- `src/train.py` — Training loop with recall-focused checkpoint selection (`macro_recall` + `macro_f1`) and early stopping.
- `src/evaluate.py` — Test-set evaluation, per-class recall/precision/F1, confusion matrices, misclassified scan grids, and side-by-side comparison reports.
- `src/gradcam.py` — Pure PyTorch Grad-CAM heatmap generation and overlay blending.
- `notebooks/train_colab.ipynb` — End-to-end Google Colab GPU training notebook.
- `app.py` — Interactive Streamlit web app for MRI upload, confidence scores, and Grad-CAM visualization.

## Setup

```bash
pip install -r requirements.txt
```

## Training & Evaluation

### Option A: Google Colab (Recommended for GPU)
1. Upload the project folder to Google Colab (or clone your repository).
2. Open `notebooks/train_colab.ipynb` with a GPU runtime and run all cells.
3. Download `artifacts_export.zip` and extract `artifacts/` into the local project root.

### Option B: Local CLI
```bash
# Train both ScratchCNN and EfficientNet-B0
python -m src.train --model all

# Or pass a local dataset folder containing Training/ and Testing/
python -m src.train --model all --dataset-dir path/to/brain-tumor-mri-dataset

# Evaluate and generate comparison reports, confusion matrices, and error grids
python -m src.evaluate --models scratch_cnn efficientnet_b0
```

## Launch Streamlit Web App

```bash
streamlit run app.py
```
