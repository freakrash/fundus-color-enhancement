"""Training loss.

`enhancement_loss` is the part of this project where a design decision
matters most: it defines what "a good enhancement" means to the optimiser.
"""
import torch

from .color import delta_e76, srgb_to_lab  # noqa: F401  (available for your loss)


def masked_mean(per_pixel: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of per_pixel (B,C,H,W) over pixels where mask (B,1,H,W) is 1."""
    assert mask.shape[1] == 1 and per_pixel.shape[-2:] == mask.shape[-2:]
    weight = mask.expand_as(per_pixel)
    return (per_pixel * weight).sum() / weight.sum().clamp(min=1.0)


def enhancement_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, loss_cfg: dict) -> torch.Tensor:
    """Image loss between the model output and the clean target.

    pred, target: (B,3,H,W) sRGB. target is in [0,1]; pred is NOT clamped.
    mask:         (B,1,H,W), 1 inside the retinal field of view.
    loss_cfg:     the [loss] table of the config file. Add your own weights
                  there (for example `lab_weight`) and read them with
                  loss_cfg["lab_weight"] -- no defaults in code.
    Returns a scalar tensor.

    TODO(you): design this loss. The line below is only a placeholder
    baseline (plain L1 in sRGB) so the pipeline runs end to end.

    Tools you have:
      masked_mean(per_pixel, mask)      mean inside the field of view
      srgb_to_lab(x)                    (B,3,H,W) sRGB -> CIELAB, differentiable
      delta_e76(lab_a, lab_b)           (B,1,H,W) perceptual colour distance
    """
    return masked_mean((pred - target).abs(), mask)
