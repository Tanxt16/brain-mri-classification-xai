"""
mri_model.py
Shared settings, model definition, preprocessing and data loading for the
brain-MRI classifier. Imported by train_model.py and by the XAI scripts so that
training and explanation use exactly the same model and preprocessing.

Adapted from 05_lrp.py (deepfindr/xai-series).
"""
import os
import random 

import numpy as np
import torch
import torch.nn as nn
import torchvision
from torch.utils.data import Subset
from torchvision import models, transforms
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------------- settings
TRAIN_ROOT = "data/brain_mri/training"
TEST_ROOT = "data/brain_mri/testing"
CHECKPOINT = "models/vgg16_brain_mri_best.pt"
OUTPUT_DIR = "outputs"

SEED = 42
IMG_SIZE = 224
VAL_FRACTION = 0.15
N_CLASSES = 4

# ImageNet statistics expected by the pretrained VGG16 weights
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_device():
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------- model
class CNNModel(nn.Module):
    """VGG16 with the last layer replaced by a 4-class output (same as 05_lrp.py)."""

    def __init__(self, pretrained=True, n_classes=N_CLASSES):
        super().__init__()
        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vgg16 = models.vgg16(weights=weights)
        in_feats = self.vgg16.classifier[6].in_features
        self.vgg16.classifier[6] = nn.Linear(in_feats, n_classes)
        # Out-of-place ReLUs so gradient hooks (Grad-CAM) and stored activations (LRP) stay valid
        for m in self.vgg16.modules():
            if isinstance(m, nn.ReLU):
                m.inplace = False

    def forward(self, x):
        return self.vgg16(x)


def load_trained_model(device=None):
    device = device or get_device()
    model = CNNModel(pretrained=False)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.to(device)
    model.eval()
    return model


# ---------------------------------------------------------------- preprocessing
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),                      # scales pixels to [0, 1]
    transforms.Normalize(MEAN, STD),
])

train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def denormalize(img_tensor):
    """Normalised CHW tensor -> HWC numpy image in [0, 1] for plotting."""
    img = img_tensor.detach().cpu().permute(1, 2, 0).numpy()
    img = img * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)


# ---------------------------------------------------------------- data
def get_datasets():
    """Return (train_subset, val_subset, test_dataset, class_names).

    The validation subset is a stratified 15 % split of the (de-duplicated)
    training folder. The test folder is never used for training or model selection.
    """
    train_aug = torchvision.datasets.ImageFolder(TRAIN_ROOT, transform=train_transform)
    train_plain = torchvision.datasets.ImageFolder(TRAIN_ROOT, transform=eval_transform)
    test = torchvision.datasets.ImageFolder(TEST_ROOT, transform=eval_transform)
    assert train_aug.class_to_idx == test.class_to_idx, "Train/test class mappings differ"

    idx = np.arange(len(train_aug))
    train_idx, val_idx = train_test_split(
        idx, test_size=VAL_FRACTION, stratify=train_aug.targets, random_state=SEED)

    return (Subset(train_aug, train_idx),   # augmented images for training
            Subset(train_plain, val_idx),   # un-augmented images for validation
            test,
            train_aug.classes)
