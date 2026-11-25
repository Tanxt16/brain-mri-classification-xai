"""
train_model.py
Fine-tunes VGG16 on the de-duplicated brain-MRI data, selects the best epoch on
the validation subset, saves the checkpoint, then evaluates ONCE on the full test set.

Outputs
  models/vgg16_brain_mri_best.pt     best checkpoint (by validation accuracy)
  outputs/environment.txt            software versions and hardware
  outputs/training_history.csv       loss/accuracy per epoch
  outputs/test_metrics.txt           accuracy, macro F1, per-class report
  outputs/test_predictions.csv       prediction + class probabilities for every test image
  outputs/confusion_matrix.png       confusion matrix (counts)
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from xai-series-master

import csv
import platform
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, ConfusionMatrixDisplay, f1_score)

from mri_model import (CHECKPOINT, OUTPUT_DIR, SEED, CNNModel, get_datasets,
                       get_device, load_trained_model, set_seed)

# ---------------------------------------------------------------- hyper-parameters
EPOCHS = 10
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
FREEZE_UP_TO = 24   # vgg16.features[0:24] (conv blocks 1-4) frozen; block 5 + classifier trained

os.makedirs(os.path.dirname(CHECKPOINT), exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
set_seed(SEED)
device = get_device()

# ---------------------------------------------------------------- environment record
env = [
    f"Python: {sys.version.split()[0]}",
    f"PyTorch: {torch.__version__}",
    f"torchvision: {torchvision.__version__}",
    f"scikit-learn: {sklearn.__version__}",
    f"OS: {platform.platform()}",
    f"Device: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU - ' + platform.processor()}",
]
with open(f"{OUTPUT_DIR}/environment.txt", "w") as f:
    f.write("\n".join(env))
print("\n".join(env), "\n")

# ---------------------------------------------------------------- data
train_set, val_set, test_set, class_names = get_datasets()
print(f"Train: {len(train_set)} | Validation: {len(val_set)} | Test: {len(test_set)}")
print("Classes:", class_names, "\n")

g = torch.Generator().manual_seed(SEED)
train_loader = torch.utils.data.DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True,
                                           num_workers=0, generator=g)
val_loader = torch.utils.data.DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
test_loader = torch.utils.data.DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

# ---------------------------------------------------------------- model
model = CNNModel(pretrained=True).to(device)
for p in model.vgg16.features[:FREEZE_UP_TO].parameters():
    p.requires_grad = False
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_total = sum(p.numel() for p in model.parameters())
print(f"Trainable parameters: {n_train:,} of {n_total:,}\n")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)


def run_epoch(loader, train):
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            if train:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if train:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * labels.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            n += labels.size(0)
    return total_loss / n, correct / n


# ---------------------------------------------------------------- training
history, best_val_acc, best_epoch = [], -1.0, -1
start = time.time()
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tr_loss, tr_acc = run_epoch(train_loader, train=True)
    va_loss, va_acc = run_epoch(val_loader, train=False)
    history.append([epoch, tr_loss, tr_acc, va_loss, va_acc])
    flag = ""
    if va_acc > best_val_acc:
        best_val_acc, best_epoch = va_acc, epoch
        torch.save(model.state_dict(), CHECKPOINT)
        flag = "  <- best, saved"
    print(f"Epoch {epoch:2d}/{EPOCHS} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
          f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - t0:.0f}s{flag}")

print(f"\nTraining time: {(time.time() - start) / 60:.1f} min")
print(f"Best epoch: {best_epoch} (validation accuracy {best_val_acc:.4f})\n")

with open(f"{OUTPUT_DIR}/training_history.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
    w.writerows(history)

# ---------------------------------------------------------------- test evaluation (once, best checkpoint)
model = load_trained_model(device)
all_probs, all_labels = [], []
with torch.no_grad():
    for inputs, labels in test_loader:
        probs = torch.softmax(model(inputs.to(device)), dim=1).cpu().numpy()
        all_probs.append(probs)
        all_labels.append(labels.numpy())
probs = np.concatenate(all_probs)
y_true = np.concatenate(all_labels)
y_pred = probs.argmax(1)

acc = accuracy_score(y_true, y_pred)
macro_f1 = f1_score(y_true, y_pred, average="macro")
report = classification_report(y_true, y_pred, target_names=class_names, digits=4)
cm = confusion_matrix(y_true, y_pred)

summary = (f"Test images evaluated: {len(y_true)}\n"
           f"Best epoch: {best_epoch} (val acc {best_val_acc:.4f})\n"
           f"Accuracy: {acc:.4f}\nMacro F1: {macro_f1:.4f}\n\n{report}\n"
           f"Confusion matrix (rows = true, cols = predicted, order {class_names}):\n{cm}\n")
print(summary)
with open(f"{OUTPUT_DIR}/test_metrics.txt", "w") as f:
    f.write(summary)

with open(f"{OUTPUT_DIR}/test_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["test_index", "file", "true_class", "pred_class", "correct"]
               + [f"p_{c}" for c in class_names])
    for i, (path, _) in enumerate(test_set.samples):
        w.writerow([i, os.path.relpath(path, "data/brain_mri"), class_names[y_true[i]],
                    class_names[y_pred[i]], int(y_true[i] == y_pred[i])]
                   + [f"{p:.4f}" for p in probs[i]])

fig, ax = plt.subplots(figsize=(7, 6))
ConfusionMatrixDisplay(cm, display_labels=class_names).plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title(f"Confusion matrix - test set (n = {len(y_true)}, counts)")
plt.xticks(rotation=30, ha="right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png", dpi=200)
print(f"Saved outputs to '{OUTPUT_DIR}/' and checkpoint to '{CHECKPOINT}'")
