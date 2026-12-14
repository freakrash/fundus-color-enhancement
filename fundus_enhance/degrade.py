"""Synthetic degradation: turns a good-quality fundus photo into a poor one.

Training pairs are (degraded, clean). Every parameter range comes from the
config file -- there are no defaults here, because these ranges define the
experiment.

Order of operations and the space each one acts in:

    sRGB -> linear light
      1. white-balance error   per-channel gain on R and B (G fixed)   [global]
      2. exposure error        one gain on all channels                [global]
      3. uneven illumination   smooth spatial gain field               [LOCAL]
    linear light -> sRGB
      4. tone-curve error      gamma on encoded values                 [global]
      5. contrast loss         scale around mid-grey 0.5               [global]
      6. saturation change     blend with luma                         [global]

Steps 1-2 and 4-6 are the same for every pixel, so a 3D LUT can undo them.
Step 3 depends on pixel position, so a 3D LUT cannot; a U-Net can.
"""
import numpy as np
import torch

from .color import linear_to_srgb, srgb_to_linear

_LUMA = (0.2126, 0.7152, 0.0722)  # Rec. 709 luma weights


def sample_params(rng: np.random.Generator, cfg: dict) -> dict:
    """Draw one set of degradation parameters, uniformly within the config ranges."""

    def u(key):
        lo, hi = cfg[key]
        assert lo <= hi, f"{key}: range {cfg[key]} is not ordered"
        return float(rng.uniform(lo, hi))

    return {
        "r_gain": u("wb_gain_range"),
        "b_gain": u("wb_gain_range"),
        "exposure": u("exposure_range"),
        "gamma": u("gamma_range"),
        "contrast": u("contrast_range"),
        "saturation": u("saturation_range"),
        "illum_strength": u("illumination_strength_range"),
        "illum_angle_rad": float(rng.uniform(0, 2 * np.pi)),
        "illum_center_xy": (float(rng.uniform(0.2, 0.8)), float(rng.uniform(0.2, 0.8))),
    }


def illumination_field(height: int, width: int, p: dict) -> torch.Tensor:
    """Smooth multiplicative gain in (0, 1], shape (1, H, W).

    A directional ramp plus an off-centre radial fall-off, the two patterns a
    misaligned fundus camera typically produces. strength 0 gives all ones.
    """
    ys = torch.linspace(0, 1, height).view(height, 1)
    xs = torch.linspace(0, 1, width).view(1, width)
    ramp = (xs - 0.5) * np.cos(p["illum_angle_rad"]) + (ys - 0.5) * np.sin(p["illum_angle_rad"])
    ramp = (ramp / np.sqrt(0.5) + 0.5).clamp(0, 1)
    cx, cy = p["illum_center_xy"]
    radial = (torch.sqrt((xs - cx) ** 2 + (ys - cy) ** 2) / np.sqrt(2.0)).clamp(0, 1)
    darkening = 0.5 * ramp + 0.5 * radial  # in [0, 1]
    return (1.0 - p["illum_strength"] * darkening).unsqueeze(0)


def degrade(clean_srgb: torch.Tensor, p: dict) -> torch.Tensor:
    """Apply the degradation to one image. (3,H,W) sRGB [0,1] -> (3,H,W) sRGB [0,1].

    Returns a new tensor; the input is not modified.
    """
    assert clean_srgb.dim() == 3 and clean_srgb.shape[0] == 3
    _, h, w = clean_srgb.shape
    lin = srgb_to_linear(clean_srgb)
    wb = torch.tensor([p["r_gain"], 1.0, p["b_gain"]]).view(3, 1, 1)
    lin = lin * wb * p["exposure"] * illumination_field(h, w, p)
    x = linear_to_srgb(lin.clamp(0, 1))
    x = x ** p["gamma"]
    x = (x - 0.5) * p["contrast"] + 0.5
    luma = (x * torch.tensor(_LUMA).view(3, 1, 1)).sum(dim=0, keepdim=True)
    x = luma + (x - luma) * p["saturation"]
    return x.clamp(0, 1)
