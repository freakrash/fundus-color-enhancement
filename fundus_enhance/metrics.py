"""Evaluation metrics. All take sRGB images in [0,1] and a field-of-view mask,
and return one value per image (a 1-D float64 tensor of length B).

  psnr_db       fidelity, higher is better. Peak value 1.0.
  ssim          structural similarity (Wang et al. 2004), higher is better.
  delta_e00     mean CIEDE2000 colour error, lower is better.
                Rule of thumb: ~1 is a just-noticeable difference.
"""
import torch
import torch.nn.functional as F

from .color import delta_e2000, srgb_to_lab

_SSIM_WINDOW, _SSIM_SIGMA = 11, 1.5  # the constants from Wang et al. (2004)
_SSIM_C1, _SSIM_C2 = 0.01**2, 0.03**2  # for a data range of 1.0


def _prep(pred, target, mask):
    assert pred.shape == target.shape and pred.shape[1] == 3 and mask.shape[1] == 1
    pred, target, mask = pred.detach().cpu().double(), target.detach().cpu().double(), mask.detach().cpu().double()
    assert (mask.flatten(1).sum(dim=1) > 0).all(), "an image has an empty mask"
    return pred.clamp(0, 1), target.clamp(0, 1), mask


def psnr_db(pred, target, mask) -> torch.Tensor:
    pred, target, mask = _prep(pred, target, mask)
    w = mask.expand_as(pred)
    mse = (((pred - target) ** 2) * w).flatten(1).sum(dim=1) / w.flatten(1).sum(dim=1)
    return 10 * torch.log10(1.0 / mse.clamp(min=1e-12))


def ssim(pred, target, mask) -> torch.Tensor:
    pred, target, mask = _prep(pred, target, mask)
    coords = torch.arange(_SSIM_WINDOW, dtype=torch.float64) - _SSIM_WINDOW // 2
    g = torch.exp(-(coords**2) / (2 * _SSIM_SIGMA**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :]).expand(3, 1, _SSIM_WINDOW, _SSIM_WINDOW).contiguous()
    blur = lambda x: F.conv2d(x, kernel, groups=3)  # "valid": no padding artefacts
    mu_p, mu_t = blur(pred), blur(target)
    var_p = blur(pred * pred) - mu_p**2
    var_t = blur(target * target) - mu_t**2
    cov = blur(pred * target) - mu_p * mu_t
    ssim_map = ((2 * mu_p * mu_t + _SSIM_C1) * (2 * cov + _SSIM_C2)) / (
        (mu_p**2 + mu_t**2 + _SSIM_C1) * (var_p + var_t + _SSIM_C2)
    )
    half = _SSIM_WINDOW // 2
    w = mask[:, :, half:-half, half:-half].expand_as(ssim_map)  # align mask with the valid region
    return (ssim_map * w).flatten(1).sum(dim=1) / w.flatten(1).sum(dim=1)


def delta_e00(pred, target, mask) -> torch.Tensor:
    pred, target, mask = _prep(pred, target, mask)
    de = delta_e2000(srgb_to_lab(pred), srgb_to_lab(target))
    return (de * mask).flatten(1).sum(dim=1) / mask.flatten(1).sum(dim=1)


METRICS = {"psnr_db": psnr_db, "ssim": ssim, "delta_e00": delta_e00}
HIGHER_IS_BETTER = {"psnr_db": True, "ssim": True, "delta_e00": False}
