"""
explain_cases.py
Selects test cases from outputs/test_predictions.csv and explains them with
LRP (lrp_vgg16.py) and Grad-CAM (gradcam_vgg16.py), using the SAME checkpoint,
image and target class for both methods.

Outputs (outputs/xai/)
  case_<ID>_<target>.png       per-case figure: MRI | LRP | Grad-CAM
  figure4_xai_cases.png        all cases in one figure (Figure 4 of the report)
  case_<ID>_<target>_lrp.npy   raw signed LRP relevance (224x224, summed over RGB)
  case_<ID>_<target>_gradcam.npy  raw Grad-CAM map (upsampled to 224x224, unnormalised)
  xai_case_metrics.csv         per-explanation numbers (scores, conservation, region metrics)
  xai_execution_log.txt        everything printed below
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from xai-series-master

import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from mri_model import OUTPUT_DIR, denormalize, get_datasets, get_device, load_trained_model
from lrp_vgg16 import EPS_SCALE, GAMMA, apply_lrp_on_vgg16
from gradcam_vgg16 import grad_cam

XAI_DIR = os.path.join(OUTPUT_DIR, "xai")
os.makedirs(XAI_DIR, exist_ok=True)

LRP_CLIP_PERCENTILE = 99.5   # colour scale limit for LRP display (raw values are saved unclipped)
HEAD_THRESHOLD = 0.05        # grey level above which a pixel counts as head (not black background)
TOP_FRACTION = 0.10          # top-10 % pixels used for the LRP vs Grad-CAM overlap
SMOOTH_KERNEL = 15           # LRP smoothed with a 15x15 mean filter before the overlap metric

# Set a test_index here to override the automatic choice, e.g. {"A": 12}
CASE_OVERRIDES = {}

log_lines = []
def log(msg=""):
    print(msg)
    log_lines.append(str(msg))


# ---------------------------------------------------------------- load model and data
device = get_device()
model = load_trained_model(device)
_, _, test_set, class_names = get_datasets()
cidx = {c: i for i, c in enumerate(class_names)}

with open(os.path.join(OUTPUT_DIR, "test_predictions.csv")) as f:
    rows = list(csv.DictReader(f))


def pick(case_id, true_cls, pred_cls):
    """Most confident test image with the given true and predicted class."""
    if case_id in CASE_OVERRIDES:
        return rows[CASE_OVERRIDES[case_id]]
    cands = [r for r in rows if r["true_class"] == true_cls and r["pred_class"] == pred_cls]
    if not cands:
        return None
    return max(cands, key=lambda r: float(r[f"p_{pred_cls}"]))


case_specs = [
    ("A", "Correctly classified glioma", "glioma_tumor", "glioma_tumor"),
    ("B", "Glioma missed - predicted no tumour", "glioma_tumor", "no_tumor"),
    ("C", "Correctly classified pituitary tumour", "pituitary_tumor", "pituitary_tumor"),
    ("D", "Correctly classified no tumour", "no_tumor", "no_tumor"),
]

jobs = []   # (case_id, description, row, target_class_name)
for cid, desc, t, p in case_specs:
    r = pick(cid, t, p)
    if r is None:
        log(f"Case {cid}: no test image with true={t}, predicted={p} - skipped")
        continue
    jobs.append((cid, desc, r, r["pred_class"]))          # explain the predicted class
    if r["true_class"] != r["pred_class"]:
        jobs.append((cid, desc, r, r["true_class"]))      # misclassified: also explain the true class

log(f"Device: {device} | LRP rules: zB (layer 0), LRP-gamma={GAMMA} (layers 1-16), "
    f"LRP-epsilon={EPS_SCALE}xRMS (17-30), LRP-0 (31-38)")
log(f"Grad-CAM layer: vgg16.features[29] (ReLU after conv5_3, 512 x 14 x 14)\n")


# ---------------------------------------------------------------- metrics helpers
def top_mask(m, frac):
    thr = np.quantile(m, 1 - frac)
    return (m >= thr) & (m > 0)   # zero-valued pixels never count as "top"


def region_metrics(rel, cam, head):
    pos = np.clip(rel, 0, None)
    lrp_in_head = pos[head].sum() / (pos.sum() + 1e-12)
    cam_in_head = cam[head].sum() / (cam.sum() + 1e-12)
    pos_s = F.avg_pool2d(torch.tensor(pos)[None, None], SMOOTH_KERNEL, stride=1,
                         padding=SMOOTH_KERNEL // 2)[0, 0].numpy()
    a, b = top_mask(pos_s, TOP_FRACTION), top_mask(cam, TOP_FRACTION)
    iou = (a & b).sum() / ((a | b).sum() + 1e-12)
    return lrp_in_head, cam_in_head, iou


# ---------------------------------------------------------------- run explanations
results = []
target_layer = model.vgg16.features[29]

for cid, desc, r, target_name in jobs:
    idx = int(r["test_index"])
    img, label = test_set[idx]
    img = img.to(device)
    t = cidx[target_name]

    # LRP
    relevance, scores, _ = apply_lrp_on_vgg16(model, img, target_class=t)
    probs = torch.softmax(scores, 0).cpu().numpy()
    rel_map = relevance[0].sum(0).cpu().numpy()            # (224, 224): sum over RGB channels
    target_logit = float(scores[t])
    conservation = rel_map.sum() / target_logit

    # Grad-CAM
    cam, cam_raw, _ = grad_cam(model, img, t, target_layer)

    # Region metrics
    mri = denormalize(img)
    head = mri.mean(2) > HEAD_THRESHOLD
    lrp_in_head, cam_in_head, iou = region_metrics(rel_map, cam, head)

    tag = f"case_{cid}_{target_name}"
    np.save(os.path.join(XAI_DIR, f"{tag}_lrp.npy"), rel_map)
    np.save(os.path.join(XAI_DIR, f"{tag}_gradcam.npy"), cam)

    pred_name = class_names[int(scores.argmax())]
    assert pred_name == r["pred_class"], "Prediction differs from test_predictions.csv"

    log(f"Case {cid} ({desc}) | test #{idx} {r['file']}")
    log(f"  true={r['true_class']} pred={pred_name} (p={probs.max():.4f}) | target={target_name} "
        f"(index {t}, logit {target_logit:.3f}, p={probs[t]:.4f})")
    log(f"  LRP input relevance tensor {tuple(relevance.shape)} -> summed over channels {rel_map.shape}; "
        f"range [{rel_map.min():.4g}, {rel_map.max():.4g}]; sum {rel_map.sum():.4f} "
        f"({conservation:.1%} of target logit)")
    log(f"  Grad-CAM raw {cam_raw.shape} -> upsampled {cam.shape}; max {cam.max():.4g}")
    log(f"  Positive LRP inside head: {lrp_in_head:.1%} | Grad-CAM inside head: {cam_in_head:.1%} | "
        f"top-10% overlap IoU: {iou:.3f}\n")

    results.append(dict(case=cid, description=desc, test_index=idx, file=r["file"],
                        true_class=r["true_class"], pred_class=pred_name,
                        pred_prob=probs.max(), target=target_name, target_index=t,
                        target_logit=target_logit, target_prob=probs[t],
                        lrp_sum=rel_map.sum(), lrp_conservation=conservation,
                        lrp_pos_in_head=lrp_in_head, gradcam_in_head=cam_in_head,
                        top10_iou=iou, mri=mri, rel=rel_map, cam=cam))


# ---------------------------------------------------------------- figures
def draw_row(axes, res, show_cbar=True):
    mri, rel, cam = res["mri"], res["rel"], res["cam"]
    lim = np.percentile(np.abs(rel), LRP_CLIP_PERCENTILE) + 1e-12
    axes[0].imshow(mri, cmap="gray")
    axes[0].set_title(f"Case {res['case']}: MRI (test #{res['test_index']})\n"
                      f"true {res['true_class']} | pred {res['pred_class']} (p={res['pred_prob']:.2f})",
                      fontsize=8)
    im1 = axes[1].imshow(rel, cmap="seismic", vmin=-lim, vmax=lim)
    axes[1].set_title(f"LRP for '{res['target']}'\nred = supports, blue = against "
                      f"(clipped at {LRP_CLIP_PERCENTILE}th pct |R|)", fontsize=8)
    axes[2].imshow(mri, cmap="gray")
    im2 = axes[2].imshow(cam / (cam.max() + 1e-12), cmap="jet", alpha=0.45, vmin=0, vmax=1)
    axes[2].set_title(f"Grad-CAM for '{res['target']}'\n(normalised to max = 1, 45% overlay)",
                      fontsize=8)
    for a in axes:
        a.axis("off")
    if show_cbar:
        plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)
        plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.02).ax.tick_params(labelsize=6)


for res in results:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    draw_row(axes, res)
    plt.tight_layout()
    plt.savefig(os.path.join(XAI_DIR, f"case_{res['case']}_{res['target']}.png"), dpi=200)
    plt.close(fig)

fig, axes = plt.subplots(len(results), 3, figsize=(12, 4.0 * len(results)), squeeze=False)
for row_axes, res in zip(axes, results):
    draw_row(row_axes, res)
plt.tight_layout()
plt.savefig(os.path.join(XAI_DIR, "figure4_xai_cases.png"), dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- save tables
keys = [k for k in results[0] if k not in ("mri", "rel", "cam")] if results else []
with open(os.path.join(XAI_DIR, "xai_case_metrics.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys)
    w.writeheader()
    for res in results:
        w.writerow({k: (f"{v:.4f}" if isinstance(v, (float, np.floating)) else v)
                    for k, v in res.items() if k in keys})

with open(os.path.join(XAI_DIR, "xai_execution_log.txt"), "w") as f:
    f.write("\n".join(log_lines))
log(f"Saved figures, raw maps and metrics to '{XAI_DIR}/'")
