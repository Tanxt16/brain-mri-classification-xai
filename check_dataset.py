import torchvision, torch
from collections import Counter
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
import hashlib, os
from collections import defaultdict

TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT  = "data/brain_mri/testing"   

train_dataset = torchvision.datasets.ImageFolder(root=TRAIN_ROOT)
test_dataset  = torchvision.datasets.ImageFolder(root=TEST_ROOT)

print("Train images:", len(train_dataset))
print("Test images :", len(test_dataset))
print("Train class_to_idx:", train_dataset.class_to_idx)
print("Test  class_to_idx:", test_dataset.class_to_idx)
print("Mappings agree:", train_dataset.class_to_idx == test_dataset.class_to_idx)

idx_to_class = {v: k for k, v in train_dataset.class_to_idx.items()}
print("Train per class:", {idx_to_class[k]: v for k, v in sorted(Counter(train_dataset.targets).items())})
print("Test  per class:", {idx_to_class[k]: v for k, v in sorted(Counter(test_dataset.targets).items())})

#make validation set
SEED = 42
idx = list(range(len(train_dataset)))
train_idx, val_idx = train_test_split(idx, test_size=0.15, stratify=train_dataset.targets, random_state=SEED)
print("Train subset:", len(train_idx), "| Validation subset:", len(val_idx))

#check duplicates
def md5(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()

def hash_split(root):
    h = defaultdict(list)
    for cls in sorted(os.listdir(root)):
        for fn in os.listdir(os.path.join(root, cls)):
            h[md5(os.path.join(root, cls, fn))].append(f"{cls}/{fn}")
    return h

train_h, test_h = hash_split(TRAIN_ROOT), hash_split(TEST_ROOT)

def summarise(h, name):
    groups = [v for v in h.values() if len(v) > 1]
    extra = sum(len(v) - 1 for v in groups)
    conflict = [v for v in groups if len({p.split('/')[0] for p in v}) > 1]
    print(f"{name}: {len(h)} unique images, {len(groups)} duplicate groups, {extra} redundant copies, {len(conflict)} groups with conflicting labels")

summarise(train_h, "Training")
summarise(test_h,  "Testing")

overlap = set(train_h) & set(test_h)
print("Test images with an exact copy in training:", sum(len(test_h[k]) for k in overlap))
for k in list(overlap)[:5]:
    print("  e.g.", test_h[k], "<->", train_h[k][:2])