"""
remove_duplicates.py
Removes exact (byte-identical, MD5) duplicate MRI images from data/brain_mri.

Rules
  1. Training: within each duplicate group, keep the first file (sorted by class/filename)
     and move the other copies out.
  2. Testing: any test image whose content also appears in training is moved out
     (all copies), so no test image was seen during training.
  3. Testing: among the remaining test images, keep the first copy of each
     duplicate group and move the others out.

Files are MOVED (not deleted) to data/removed_duplicates/, so the step is reversible.
A log of every moved file is written to data/removed_duplicates/removed_log.csv.
"""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  

import csv
import hashlib
import shutil
from collections import Counter, defaultdict

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
REMOVED_ROOT = "data/removed_duplicates"
IMG_EXT = (".jpg", ".jpeg", ".png")

if os.path.exists(REMOVED_ROOT):
    raise SystemExit(f"'{REMOVED_ROOT}' already exists - duplicates were already removed. "
                     "Move the files back first if you want to run this again.")


def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def list_images(root):
    """Return [(class, filename, full_path)] in a fixed, sorted order."""
    items = []
    for cls in sorted(os.listdir(root)):
        cls_dir = os.path.join(root, cls)
        if not os.path.isdir(cls_dir):
            continue
        for fn in sorted(os.listdir(cls_dir)):
            if fn.lower().endswith(IMG_EXT):
                items.append((cls, fn, os.path.join(cls_dir, fn)))
    return items


def class_counts(root):
    return Counter(cls for cls, _, _ in list_images(root))


def group_by_hash(items):
    groups = defaultdict(list)
    for cls, fn, path in items:
        groups[md5(path)].append((cls, fn, path))
    return groups


before_train, before_test = class_counts(TRAIN_ROOT), class_counts(TEST_ROOT)

train_groups = group_by_hash(list_images(TRAIN_ROOT))
test_groups = group_by_hash(list_images(TEST_ROOT))

to_move = []  # (split, reason, cls, fn, path, hash, kept_copy)

# Rule 1 - duplicates inside training
for h, files in train_groups.items():
    keep = files[0]
    for cls, fn, path in files[1:]:
        to_move.append(("training", "duplicate_within_training", cls, fn, path, h,
                        f"training/{keep[0]}/{keep[1]}"))

# Rules 2 and 3 - testing
for h, files in test_groups.items():
    if h in train_groups:
        kept = train_groups[h][0]
        for cls, fn, path in files:
            to_move.append(("testing", "test_image_also_in_training", cls, fn, path, h,
                            f"training/{kept[0]}/{kept[1]}"))
    else:
        keep = files[0]
        for cls, fn, path in files[1:]:
            to_move.append(("testing", "duplicate_within_testing", cls, fn, path, h,
                            f"testing/{keep[0]}/{keep[1]}"))

# Move files and write log
os.makedirs(REMOVED_ROOT)
log_path = os.path.join(REMOVED_ROOT, "removed_log.csv")
with open(log_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["split", "reason", "class", "filename", "md5", "identical_to_kept_file"])
    for split, reason, cls, fn, path, h, kept in to_move:
        dest_dir = os.path.join(REMOVED_ROOT, split, cls)
        os.makedirs(dest_dir, exist_ok=True)
        shutil.move(path, os.path.join(dest_dir, fn))
        w.writerow([split, reason, cls, fn, h, kept])

after_train, after_test = class_counts(TRAIN_ROOT), class_counts(TEST_ROOT)

# Report
print("Files moved by reason:")
for reason, n in Counter(r for _, r, *_ in to_move).items():
    print(f"  {reason}: {n}")
print(f"  TOTAL moved: {len(to_move)}\n")

print(f"{'Class':<18}{'Train before':>13}{'Train after':>12}{'Test before':>12}{'Test after':>11}")
classes = sorted(set(before_train) | set(before_test))
for c in classes:
    print(f"{c:<18}{before_train[c]:>13}{after_train[c]:>12}{before_test[c]:>12}{after_test[c]:>11}")
print(f"{'Total':<18}{sum(before_train.values()):>13}{sum(after_train.values()):>12}"
      f"{sum(before_test.values()):>12}{sum(after_test.values()):>11}")
print(f"\nLog written to {log_path}")
