"""Colour-space conversions and colour-difference formulas.

Conventions used everywhere in this project
-------------------------------------------
* Images are torch tensors shaped (B, 3, H, W), channel order R, G, B.
* "sRGB" means display-encoded values in [0, 1] (what is stored in a PNG).
* "linear" means linear-light RGB in [0, 1] with sRGB primaries.
* CIELAB uses the D65 white point (2-degree observer), L in [0, 100].

References
----------
* IEC 61966-2-1 (sRGB transfer function and RGB->XYZ matrix).
* Sharma, Wu, Dalal (2005), "The CIEDE2000 color-difference formula:
  implementation notes, supplementary test data, and mathematical observations".
"""
import math

import torch

# sRGB (linear) -> CIE XYZ, D65. Rows are X, Y, Z.
_RGB_TO_XYZ = (
    (0.4124564, 0.3575761, 0.1804375),
    (0.2126729, 0.7151522, 0.0721750),
    (0.0193339, 0.1191920, 0.9503041),
)
_D65_WHITE_XYZ = (0.95047, 1.00000, 1.08883)
_LAB_DELTA = 6.0 / 29.0


def srgb_to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """Display-encoded sRGB [0,1] -> linear light [0,1]."""
    srgb = srgb.clamp(0.0, 1.0)
    low = srgb / 12.92
    high = ((srgb + 0.055) / 1.055) ** 2.4
    return torch.where(srgb <= 0.04045, low, high)


def linear_to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Linear light [0,1] -> display-encoded sRGB [0,1]."""
    linear = linear.clamp(0.0, 1.0)
    low = linear * 12.92
    # clamp inside the power keeps the gradient finite at 0
    high = 1.055 * linear.clamp(min=1e-8) ** (1.0 / 2.4) - 0.055
    return torch.where(linear <= 0.0031308, low, high)


def srgb_to_lab(srgb: torch.Tensor) -> torch.Tensor:
    """sRGB (B,3,H,W) in [0,1] -> CIELAB (B,3,H,W): L in [0,100], a, b.

    Differentiable, so it can be used inside a training loss.
    """
    assert srgb.dim() == 4 and srgb.shape[1] == 3, f"expected (B,3,H,W), got {tuple(srgb.shape)}"
    lin = srgb_to_linear(srgb)
    m = torch.tensor(_RGB_TO_XYZ, dtype=lin.dtype, device=lin.device)
    xyz = torch.einsum("ij,bjhw->bihw", m, lin)
    white = torch.tensor(_D65_WHITE_XYZ, dtype=lin.dtype, device=lin.device).view(1, 3, 1, 1)
    t = xyz / white
    f = torch.where(
        t > _LAB_DELTA**3,
        t.clamp(min=1e-8) ** (1.0 / 3.0),
        t / (3 * _LAB_DELTA**2) + 4.0 / 29.0,
    )
    fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
    return torch.stack((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), dim=1)


def delta_e76(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """CIE76 colour difference: Euclidean distance in Lab. (B,3,H,W) -> (B,1,H,W).

    Smooth and cheap, so it suits a training loss. The small epsilon keeps the
    gradient finite where the two colours are identical.
    """
    return torch.sqrt(((lab1 - lab2) ** 2).sum(dim=1, keepdim=True) + 1e-8)


def delta_e2000(lab1: torch.Tensor, lab2: torch.Tensor) -> torch.Tensor:
    """CIEDE2000 colour difference (kL = kC = kH = 1). (B,3,H,W) -> (B,1,H,W).

    Intended as an evaluation metric, not a loss: it has hue discontinuities.
    Follows the step numbering of Sharma et al. (2005).
    """
    assert lab1.shape == lab2.shape and lab1.shape[1] == 3
    lab1, lab2 = lab1.double(), lab2.double()
    L1, a1, b1 = lab1[:, 0], lab1[:, 1], lab1[:, 2]
    L2, a2, b2 = lab2[:, 0], lab2[:, 1], lab2[:, 2]

    c_bar = (torch.sqrt(a1**2 + b1**2) + torch.sqrt(a2**2 + b2**2)) / 2
    g = 0.5 * (1 - torch.sqrt(c_bar**7 / (c_bar**7 + 25.0**7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = torch.sqrt(a1p**2 + b1**2), torch.sqrt(a2p**2 + b2**2)
    h1p = torch.rad2deg(torch.atan2(b1, a1p)) % 360.0  # atan2(0,0) = 0, as required
    h2p = torch.rad2deg(torch.atan2(b2, a2p)) % 360.0
    achromatic = (c1p * c2p) == 0

    d_lp = L2 - L1
    d_cp = c2p - c1p
    dh = h2p - h1p
    dh = torch.where(dh > 180, dh - 360, dh)
    dh = torch.where(dh < -180, dh + 360, dh)
    dh = torch.where(achromatic, torch.zeros_like(dh), dh)
    d_hp = 2 * torch.sqrt(c1p * c2p) * torch.sin(torch.deg2rad(dh / 2))

    l_bar = (L1 + L2) / 2
    c_barp = (c1p + c2p) / 2
    h_sum = h1p + h2p
    h_bar = torch.where(
        (h1p - h2p).abs() <= 180,
        h_sum / 2,
        torch.where(h_sum < 360, (h_sum + 360) / 2, (h_sum - 360) / 2),
    )
    h_bar = torch.where(achromatic, h_sum, h_bar)

    t = (
        1
        - 0.17 * torch.cos(torch.deg2rad(h_bar - 30))
        + 0.24 * torch.cos(torch.deg2rad(2 * h_bar))
        + 0.32 * torch.cos(torch.deg2rad(3 * h_bar + 6))
        - 0.20 * torch.cos(torch.deg2rad(4 * h_bar - 63))
    )
    d_theta = 30 * torch.exp(-(((h_bar - 275) / 25) ** 2))
    r_c = 2 * torch.sqrt(c_barp**7 / (c_barp**7 + 25.0**7))
    s_l = 1 + 0.015 * (l_bar - 50) ** 2 / torch.sqrt(20 + (l_bar - 50) ** 2)
    s_c = 1 + 0.045 * c_barp
    s_h = 1 + 0.015 * c_barp * t
    r_t = -torch.sin(torch.deg2rad(2 * d_theta)) * r_c

    de_sq = (
        (d_lp / s_l) ** 2
        + (d_cp / s_c) ** 2
        + (d_hp / s_h) ** 2
        + r_t * (d_cp / s_c) * (d_hp / s_h)
    )
    return torch.sqrt(de_sq.clamp(min=0)).unsqueeze(1)


# Sanity anchor used by the tests: L* of an 18% grey card.
L_STAR_18_PERCENT_GREY = 116.0 * math.pow(0.18, 1.0 / 3.0) - 16.0
