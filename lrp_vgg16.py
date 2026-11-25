"""
lrp_vgg16.py
Layer-wise Relevance Propagation for the VGG16 brain-MRI classifier.

Adapted from 05_lrp.py (deepfindr/xai-series), which follows the LRP tutorial of
Montavon et al. (https://git.tu-berlin.de/gmontavon/lrp-tutorial).

Changes to the starter implementation
  * Explanation target can be any class (default: predicted class). Only the target
    logit is kept as the starting relevance; all other outputs are set to zero.
  * Works on CPU or GPU (converted dense layers are created on the model's device).
  * Pixel layer uses the z^B (bounded-input) rule - the "potential step 5" left open
    in the starter code - because normalised MRI inputs can be negative, which the
    LRP-gamma rule does not handle correctly.
  * Returns the raw (unnormalised) input relevance; display scaling is done separately.
"""
import copy

import torch
import torch.nn as nn

from mri_model import MEAN, STD

# Rule parameters (same values as the starter script)
GAMMA = 0.25          # LRP-gamma: weight on positive parameters, layers 0-16
EPS_SCALE = 0.25      # LRP-epsilon: epsilon = 0.25 x RMS of z, layers 17-30
STABILISER = 1e-6     # small constant to avoid division by zero (sign-aware, see stabilise)


def stabilise(z, eps):
    """Move z away from zero in the direction of its sign (sign(0) treated as +).

    The starter code added +1e-9 regardless of sign, which can turn a small negative
    z into exactly 0 and produce NaN relevance.
    """
    return z + eps * torch.where(z >= 0, torch.ones_like(z), -torch.ones_like(z))


def new_layer(layer, g):
    """Clone a layer and pass its parameters through the function g."""
    layer = copy.deepcopy(layer)
    try:
        layer.weight = nn.Parameter(g(layer.weight))
    except AttributeError:
        pass
    try:
        layer.bias = nn.Parameter(g(layer.bias))
    except AttributeError:
        pass
    return layer


def dense_to_conv(layers):
    """Convert the dense classifier layers to equivalent convolutions (from the starter code)."""
    newlayers = []
    for i, layer in enumerate(layers):
        if isinstance(layer, nn.Linear):
            dev = layer.weight.device
            if i == 0:
                m, n = 512, layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 7).to(dev)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 7, 7))
            else:
                m, n = layer.weight.shape[1], layer.weight.shape[0]
                newlayer = nn.Conv2d(m, n, 1).to(dev)
                newlayer.weight = nn.Parameter(layer.weight.reshape(n, m, 1, 1))
            newlayer.bias = nn.Parameter(layer.bias)
            newlayers.append(newlayer)
        else:
            newlayers.append(layer)
    return newlayers


def get_linear_layer_indices(model):
    offset = len(model.vgg16._modules["features"]) + 1
    return [offset + i for i, layer in enumerate(model.vgg16._modules["classifier"])
            if isinstance(layer, nn.Linear)]


def rule_name(layer_idx):
    """Which LRP rule is applied at a given layer index of the flattened network."""
    if layer_idx == 0:
        return "zB (pixel layer)"
    if layer_idx <= 16:
        return "LRP-gamma"
    if layer_idx <= 30:
        return "LRP-epsilon"
    return "LRP-0"


def _zb_first_layer(layer, x, r_next):
    """z^B rule for the input layer: pixels are bounded between the normalised values of 0 and 1."""
    mean = torch.tensor(MEAN, device=x.device).reshape(1, -1, 1, 1)
    std = torch.tensor(STD, device=x.device).reshape(1, -1, 1, 1)
    x = x.detach().requires_grad_(True)
    lb = (torch.zeros_like(x) + (0 - mean) / std).requires_grad_(True)   # lowest possible input
    hb = (torch.zeros_like(x) + (1 - mean) / std).requires_grad_(True)   # highest possible input
    z = layer.forward(x)
    z = z - new_layer(layer, lambda p: p.clamp(min=0)).forward(lb)
    z = z - new_layer(layer, lambda p: p.clamp(max=0)).forward(hb)
    z = stabilise(z, STABILISER)
    s = (r_next / z).detach()
    (z * s).sum().backward()
    return (x * x.grad + lb * lb.grad + hb * hb.grad).detach()


def apply_lrp_on_vgg16(model, image, target_class=None, use_zb_first_layer=True):
    """Run LRP for one image.

    Args
        model: trained CNNModel in eval mode
        image: normalised tensor (3, H, W) on the model's device
        target_class: class index to explain (None = predicted class)
    Returns
        relevance: tensor (1, 3, H, W) - raw signed relevance per input pixel and channel
        scores: tensor (n_classes,) - output logits
        target_class: int
    """
    model.eval()
    image = image.unsqueeze(0)

    # Step 1: flatten the network into a list of layers (dense layers converted to conv)
    layers = (list(model.vgg16._modules["features"])
              + [model.vgg16._modules["avgpool"]]
              + dense_to_conv(list(model.vgg16._modules["classifier"])))
    linear_idx = get_linear_layer_indices(model)
    n_layers = len(layers)

    # Step 2: forward pass, storing every activation
    activations = [image] + [None] * n_layers
    with torch.no_grad():
        for l in range(n_layers):
            if l == linear_idx[0]:
                activations[l] = activations[l].reshape((1, 512, 7, 7))
            out = layers[l].forward(activations[l])
            if isinstance(layers[l], nn.AdaptiveAvgPool2d):
                out = torch.flatten(out, start_dim=1)
            activations[l + 1] = out

    # Step 3: initial relevance = target logit only
    scores = activations[-1].reshape(-1)
    if target_class is None:
        target_class = int(scores.argmax())
    r_out = torch.zeros_like(activations[-1])
    r_out[0, target_class] = activations[-1][0, target_class]

    # Step 4: propagate relevance backwards layer by layer
    relevances = [None] * n_layers + [r_out]
    with torch.enable_grad():
        for l in range(n_layers)[::-1]:
            layer = layers[l]
            if isinstance(layer, nn.MaxPool2d):          # max-pooling treated as average pooling
                layer = nn.AvgPool2d(2)
            if isinstance(layer, (nn.Conv2d, nn.AvgPool2d, nn.Linear)):
                if l == 0 and use_zb_first_layer:
                    relevances[0] = _zb_first_layer(layer, activations[0], relevances[1])
                    continue
                a = activations[l].detach().requires_grad_(True)
                if l <= 16:      # lower layers: LRP-gamma, favour positive contributions
                    rho = lambda p: p + GAMMA * p.clamp(min=0)
                    incr = lambda z: stabilise(z, STABILISER)
                elif l <= 30:    # middle layers: LRP-epsilon, absorb weak/noisy contributions
                    rho = lambda p: p
                    incr = lambda z: stabilise(z, STABILISER + EPS_SCALE * ((z ** 2).mean() ** .5).detach())
                else:            # dense (upper) layers: LRP-0
                    rho = lambda p: p
                    incr = lambda z: stabilise(z, STABILISER)
                z = incr(new_layer(layer, rho).forward(a))
                s = (relevances[l + 1] / z).detach()
                (z * s).sum().backward()
                relevances[l] = (a * a.grad).detach()
            else:                # ReLU, Dropout, AdaptiveAvgPool: relevance passed through
                relevances[l] = relevances[l + 1]

    if not torch.isfinite(relevances[0]).all():
        raise RuntimeError("LRP produced non-finite relevance values")
    return relevances[0], scores.detach(), target_class
