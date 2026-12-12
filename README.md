# WQF7009 Assignment 3 — Pneumonia Classification and XAI

Code and experiment outputs for chest X-ray pneumonia classification comparing Custom CNN, VGG16, and MobileNetV2, with Grad-CAM and RISE explanations on the selected model.

## Environment

- Python 3.9.6, TensorFlow 2.20.0, Keras 3.10.0
- numpy, pandas, scikit-learn, scipy, matplotlib, pillow, kagglehub (pinned in `requirements.txt`)

## Dataset (not committed)

Download [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) and place under `data/chest_xray/` (with `train/`, `val/`, `test/`), or omit `--data` to download via `kagglehub`.

## Run

```bash
pip install -r requirements.txt
python run_all.py --data data/chest_xray --output outputs --clean
```

Or run step by step:

```bash
python prepare_data.py --data data/chest_xray --output outputs
python train_eval.py --manifest outputs/data_manifest.csv --output outputs
python run_xai.py --output outputs --masks 1000
```

## Scripts

| File | Purpose |
|---|---|
| `prepare_data.py` | Image verification, SHA-256 duplicate/patient-overlap audit, X/y separation, 80/20 split, class weights, Task 1 plots |
| `models.py` | `cnn`, `vgg16`, `mobilenetv2` definitions, preprocessing, training augmentation |
| `train_eval.py` | Three-model training, validation F1 selection, test evaluation, Task 2 plots |
| `run_xai.py` | Grad-CAM and RISE on 4 test cases (TN, TP, FP, FN), seed stability and deletion checks |
| `run_all.py` / `assignment3.py` | End-to-end runner |
| `Assignment3_Own_Code.ipynb` | Notebook interface for Tasks 1–6 |

## Outputs

`outputs/` stores `data_manifest.csv`, `data_summary.json`, `excluded_images.csv`, `environment.json`, `training_history.csv`, `metrics.csv`, `predictions.csv`, `threshold_analysis.json`, `selected_model.json`, `cases.csv`, `xai_metrics.json`, `figure1*`–`figure5*`, and individual `gradcam_*.png` / `rise_*.png` panels. Model checkpoints (`outputs/checkpoints/*.keras`) are git-ignored.
