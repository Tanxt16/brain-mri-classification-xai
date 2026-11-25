"""
gradcam_vgg16.py
Grad-CAM (Selvaraju et al., 2017) for the VGG16 brain-MRI classifier,
implemented directly with PyTorch hooks (no extra library needed).
"""
import torch
import torch.nn.functional as F


def grad_cam(model, image, target_class, target_layer):
    """Return (cam_upsampled HxW in [0, max], cam_raw hxw, channel_weights) for one image.

    The map is ReLU( sum_k  alpha_k * A_k ), where A_k are the target layer's feature maps
    and alpha_k is the spatial mean of d(target logit)/d(A_k).
    """
    model.eval()
    store = {}

    def fwd_hook(module, inputs, output):
        store["act"] = output
        output.register_hook(lambda g: store.__setitem__("grad", g))

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.zero_grad()
        with torch.enable_grad():
            x = image.unsqueeze(0).clone().requires_grad_(True)
            logits = model(x)
            logits[0, target_class].backward()
    finally:
        handle.remove()

    act = store["act"].detach()[0]      # (K, h, w)
    grad = store["grad"].detach()[0]    # (K, h, w)
    weights = grad.mean(dim=(1, 2))     # alpha_k
    cam_raw = torch.relu((weights[:, None, None] * act).sum(0))
    cam = F.interpolate(cam_raw[None, None], size=image.shape[-2:],
                        mode="bilinear", align_corners=False)[0, 0]
    return cam.cpu().numpy(), cam_raw.cpu().numpy(), weights.cpu().numpy()
