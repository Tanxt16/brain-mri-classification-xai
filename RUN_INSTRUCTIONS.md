# WQF7009 Assignment 2 – Run instructions

Brain-MRI tumour classification (VGG16) explained with LRP and Grad-CAM.
All scripts change into their own folder on start, so they can be run from anywhere.

## Environment used for the report
- Windows 11 (build 26200), NVIDIA GeForce RTX 5060 Ti (16 GB), CUDA 12.8
- Python 3.14.2, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, scikit-learn 1.8.0, NumPy, Matplotlib
- Exact versions are written to `outputs/environment.txt` by `train_model.py`

Install (GPU, CUDA 12.8):
```
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install scikit-learn matplotlib numpy
```
CPU-only also works (training takes roughly 1–2 h instead of ~3 min).

## Data
1. Download https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet
2. Copy `Training` -> `data/brain_mri/training` and `Testing` -> `data/brain_mri/testing`
   (lower-case folder names; keep the four class sub-folders).

## Run order
| Step | Command | Purpose | Main outputs |
|---|---|---|---|
| 1 | `python check_dataset.py` | Loader check, class mapping, validation split, duplicate check | printed output (Section 3) |
| 2 | `python remove_duplicates.py` | Moves exact duplicates and train/test overlaps out of the data (run once) | `data/removed_duplicates/`, `removed_log.csv` |
| 3 | `python check_dataset.py` | Confirms 0 duplicates remain | printed output |
| 4 | `python train_model.py` | Trains VGG16, selects best epoch on validation, evaluates once on test | `models/vgg16_brain_mri_best.pt`, `outputs/*` |
| 5 | `python explain_cases.py` | LRP + Grad-CAM on selected test cases | `outputs/xai/*` |

## Code files
- `mri_model.py` – settings, model (`CNNModel`), preprocessing, data split, checkpoint loading
- `train_model.py` – training, model selection, test evaluation, confusion matrix
- `lrp_vgg16.py` – LRP for VGG16 (adapted from `05_lrp.py`)
- `gradcam_vgg16.py` – Grad-CAM with PyTorch hooks
- `explain_cases.py` – case selection, explanations, figures and metrics
- `05_lrp.py` – original starter script (unchanged, for reference)

Random seed: 42 (Python, NumPy, PyTorch, DataLoader, validation split).
