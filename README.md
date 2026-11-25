# Explainable AI for Brain-Tumour MRI Classification (LRP & Grad-CAM)

WQF7009 Explainable Artificial Intelligence – Assignment 2

A VGG16 classifier is fine-tuned to sort brain MRI slices into four classes
(**glioma, meningioma, pituitary tumour, no tumour**). Its predictions are explained with
**Layer-wise Relevance Propagation (LRP)** and **Grad-CAM**, applied to the same checkpoint,
images and target class so the two methods can be compared fairly.

> ⚠️ Research and coursework only. This model is **not** a medical device and must not be used for diagnosis.

---

## Results at a glance

| Measure | Value |
|---|---|
| Test images (after de-duplication) | 250 |
| Test accuracy | 71.2 % (95 % CI 65.3–76.5 %) |
| Macro F1 | 0.686 |
| Validation accuracy (best epoch 9) | 92.6 % |
| Glioma recall / precision | 28.6 % / 92.3 % |
| Tumour images predicted as "no tumour" | 12.0 % (28 / 233) |

**Main XAI finding:** for correctly classified glioma and pituitary cases, both LRP and Grad-CAM
point to the visible lesion. For "no tumour" predictions, LRP points to the skull outline and
Grad-CAM partly to the background. In a glioma that was misclassified as "no tumour", LRP shows the lesion as evidence
*against* the predicted class, which suggests a possible shortcut.

![LRP and Grad-CAM for four test cases](outputs/xai/figure4_xai_cases.png)

---

## Repository structure

```
├── mri_model.py          # shared settings, VGG16 model, preprocessing, data split, checkpoint loading
├── train_model.py        # training, best-epoch selection on validation, single test evaluation
├── lrp_vgg16.py          # LRP for VGG16 (adapted from 05_lrp.py; zB / gamma / epsilon / LRP-0 rules)
├── gradcam_vgg16.py      # Grad-CAM implemented with PyTorch hooks
├── explain_cases.py      # picks test cases, runs LRP + Grad-CAM, saves figures and metrics
├── check_dataset.py      # loader check, class mapping, validation split, duplicate check
├── remove_duplicates.py  # moves exact duplicates / train-test overlaps out of the data (run once)
├── 05_lrp.py             # original starter script (unchanged, for reference)
├── 00_…04_*.py, utils.py # other starter scripts from deepfindr/xai-series (not used)
├── data/
│   ├── brain_mri/        # put the dataset here (not included in the repo, see below)
│   └── removed_duplicates/removed_log.csv   # record of every removed duplicate
├── models/               # trained checkpoint (not included – recreate with train_model.py)
└── outputs/
    ├── environment.txt, training_history.csv, test_metrics.txt,
    │   test_predictions.csv, confusion_matrix.png
    └── xai/              # per-case figures, raw LRP / Grad-CAM maps (.npy), metrics, log
```

---

## Setup

### 1. Environment
Tested with Windows 11, Python 3.14.2, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128,
scikit-learn 1.8.0, on an NVIDIA RTX 5060 Ti (CUDA 12.8).

```bash
# GPU (CUDA 12.8)
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# or CPU only
python -m pip install torch torchvision

python -m pip install scikit-learn matplotlib numpy
```
On CPU, training takes about 1–2 hours instead of about 3 minutes.

### 2. Dataset
The images are **not** stored in this repository. Download them from
[SartajBhuvaji/Brain-Tumor-Classification-DataSet](https://github.com/SartajBhuvaji/Brain-Tumor-Classification-DataSet)
and copy them as follows (use lower-case folder names):

```
Training/  ->  data/brain_mri/training/
Testing/   ->  data/brain_mri/testing/
```
Each folder must contain `glioma_tumor/`, `meningioma_tumor/`, `no_tumor/`, `pituitary_tumor/`.

---

## How to run

Run the scripts in this order from the project folder:

| Step | Command | What it does |
|---|---|---|
| 1 | `python check_dataset.py` | Checks loading, class mapping, the validation split and duplicates |
| 2 | `python remove_duplicates.py` | Moves 93 training duplicates, 88 test images also in training, and remaining test duplicates to `data/removed_duplicates/` (**run once**) |
| 3 | `python check_dataset.py` | Confirms that no duplicates remain (2,777 train / 250 test) |
| 4 | `python train_model.py` | Trains VGG16 (10 epochs, seed 42), saves the best checkpoint, evaluates on the test set |
| 5 | `python explain_cases.py` | Runs LRP and Grad-CAM on the selected cases and writes `outputs/xai/` |

Every script changes into its own folder when it starts, so you can also run it from VS Code with the Run button.

---

## Method summary

- **Model:** ImageNet-pretrained VGG16 with the last layer replaced by a 4-class output; conv blocks 1–4 frozen;
  Adam (lr 1e-4), batch size 32, 10 epochs; best epoch chosen by validation accuracy (15 % stratified split).
- **Preprocessing:** 224 × 224, ImageNet normalisation; training augmentation = horizontal flip and ±10° rotation.
- **LRP:** zᴮ rule (pixel layer), LRP-γ γ = 0.25 (conv blocks 1–3), LRP-ε 0.25 × RMS (conv blocks 4–5),
  LRP-0 (dense layers), sign-aware stabiliser 1e-6; signed relevance summed over RGB channels.
- **Grad-CAM:** layer `vgg16.features[29]` (ReLU after conv5_3, 14 × 14), upsampled with bilinear interpolation.
- **Comparison metrics:** share of positive relevance inside the head, top-10 % IoU between the methods, LRP conservation ratio.

## Limitations
- Single 2-D slices with no patient IDs or scan metadata; labels are not histologically confirmed.
- Large gap between validation and test accuracy (dataset shift); probabilities are not calibrated.
- Heatmaps are not tumour segmentations, and no clinician reviewed them; no faithfulness (perturbation) test was run.

---

## Acknowledgements and references
- Dataset: S. Bhuvaji et al., *Brain-Tumor-Classification-DataSet*, GitHub.
- Starter code: DeepFindr, [xai-series](https://github.com/deepfindr/xai-series) (`05_lrp.py`), based on the
  [LRP tutorial](https://git.tu-berlin.de/gmontavon/lrp-tutorial) by G. Montavon.
- Bach et al. (2015), *On pixel-wise explanations … by layer-wise relevance propagation*, PLOS ONE.
- Montavon et al. (2019), *Layer-wise relevance propagation: An overview*, Springer LNCS 11700.
- Selvaraju et al. (2017), *Grad-CAM: Visual explanations from deep networks …*, ICCV.
- Simonyan & Zisserman (2015), *Very deep convolutional networks for large-scale image recognition*, ICLR.
