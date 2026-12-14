"""The two models being compared.

Both take a degraded sRGB image (B,3,H,W) in [0,1] and return
    (enhanced image (B,3,H,W), aux dict)
so the training and evaluation code is identical for both.

* AdaptiveLUT -- image-adaptive 3D lookup table, after Zeng et al. (2020),
  "Learning Image-adaptive 3D Lookup Tables for High Performance Photo
  Enhancement in Real-time". A small CNN looks at a thumbnail and predicts how
  to blend a few learned basis LUTs; the blended LUT recolours every pixel.
  It is a pure colour mapping: resolution independent, but blind to position.

* SmallUNet -- a residual U-Net. Sees spatial context, so it can fix
  position-dependent problems, but its behaviour can change with resolution.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def identity_lut(size: int) -> torch.Tensor:
    """LUT that maps every colour to itself. Shape (3, S, S, S), indexed [c, r, g, b]."""
    axis = torch.linspace(0, 1, size)
    r, g, b = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack((r, g, b), dim=0)


def apply_lut(img: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Recolour img through lut using trilinear interpolation.

    img: (B,3,H,W) in [0,1].   lut: (B,3,S,S,S), indexed [batch, c, r, g, b].
    Written with gather instead of grid_sample so it runs on any device.
    """
    b, c, h, w = img.shape
    s = lut.shape[-1]
    assert c == 3 and lut.shape == (b, 3, s, s, s), f"img {tuple(img.shape)} vs lut {tuple(lut.shape)}"
    pos = img.clamp(0, 1).reshape(b, 3, h * w) * (s - 1)  # continuous grid coordinate
    lo = pos.floor().clamp(max=s - 2)  # lower corner of the enclosing cell
    frac = pos - lo  # in [0, 1]
    lo = lo.long()
    flat = lut.reshape(b, 3, s**3)
    out = torch.zeros_like(pos)
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                idx = (lo[:, 0] + dr) * s * s + (lo[:, 1] + dg) * s + (lo[:, 2] + db)  # (B, HW)
                corner = flat.gather(2, idx.unsqueeze(1).expand(b, 3, h * w))
                weight = (
                    (frac[:, 0] if dr else 1 - frac[:, 0])
                    * (frac[:, 1] if dg else 1 - frac[:, 1])
                    * (frac[:, 2] if db else 1 - frac[:, 2])
                )
                out = out + corner * weight.unsqueeze(1)
    return out.reshape(b, 3, h, w)


def lut_regularizers(lut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(smoothness, monotonicity) penalties for a batch of LUTs (B,3,S,S,S).

    smoothness:   mean squared difference between neighbouring LUT entries.
                  Rough LUTs cause banding in smooth image regions.
    monotonicity: penalises output that DEcreases as input increases, which
                  would invert tones.
    """
    smooth, mono = 0.0, 0.0
    for dim in (2, 3, 4):
        diff = lut.diff(dim=dim)
        smooth = smooth + (diff**2).mean()
        mono = mono + F.relu(-diff).mean()
    return smooth, mono


def _block(c_in: int, c_out: int, stride: int = 1) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1),
        nn.InstanceNorm2d(c_out, affine=True),
        nn.LeakyReLU(0.2),
    )


class AdaptiveLUT(nn.Module):
    def __init__(self, lut_size: int, n_basis: int, thumbnail_size: int):
        super().__init__()
        # five stride-2 layers: 64 px is the smallest thumbnail that leaves a 2x2 map
        assert thumbnail_size >= 64, f"lut_thumbnail_size must be >= 64, got {thumbnail_size}"
        self.thumbnail_size = thumbnail_size
        # Basis 0 starts as the identity, the rest as zero, and the predictor
        # starts by outputting weights (1, 0, 0, ...): at initialisation the
        # model returns its input unchanged.
        basis = torch.zeros(n_basis, 3, lut_size, lut_size, lut_size)
        basis[0] = identity_lut(lut_size)
        self.basis = nn.Parameter(basis)
        self.predictor = nn.Sequential(
            _block(3, 16, 2), _block(16, 32, 2), _block(32, 64, 2), _block(64, 128, 2), _block(128, 128, 2),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, n_basis),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        with torch.no_grad():
            self.predictor[-1].bias.copy_(torch.tensor([1.0] + [0.0] * (n_basis - 1)))

    def predict_lut(self, img: torch.Tensor) -> torch.Tensor:
        """One LUT per image, (B,3,S,S,S), predicted from a fixed-size thumbnail."""
        t = self.thumbnail_size
        thumb = F.interpolate(img, size=(t, t), mode="bilinear", antialias=True, align_corners=False)
        weights = self.predictor(thumb)  # (B, n_basis)
        return torch.einsum("bn,ncijk->bcijk", weights, self.basis)

    def forward(self, img: torch.Tensor):
        lut = self.predict_lut(img)
        return apply_lut(img, lut), {"lut": lut}


class SmallUNet(nn.Module):
    def __init__(self, base_channels: int):
        super().__init__()
        c = base_channels
        self.enc1 = nn.Sequential(_block(3, c), _block(c, c))
        self.enc2 = nn.Sequential(_block(c, 2 * c, 2), _block(2 * c, 2 * c))
        self.enc3 = nn.Sequential(_block(2 * c, 4 * c, 2), _block(4 * c, 4 * c))
        self.bottleneck = nn.Sequential(_block(4 * c, 8 * c, 2), _block(8 * c, 8 * c))
        self.dec3 = nn.Sequential(_block(8 * c + 4 * c, 4 * c), _block(4 * c, 4 * c))
        self.dec2 = nn.Sequential(_block(4 * c + 2 * c, 2 * c), _block(2 * c, 2 * c))
        self.dec1 = nn.Sequential(_block(2 * c + c, c), _block(c, c))
        self.head = nn.Conv2d(c, 3, 1)
        nn.init.zeros_(self.head.weight)  # start as the identity mapping, like the LUT model
        nn.init.zeros_(self.head.bias)

    def forward(self, img: torch.Tensor):
        assert img.shape[-2] % 8 == 0 and img.shape[-1] % 8 == 0, f"H and W must be multiples of 8, got {tuple(img.shape)}"
        e1 = self.enc1(img)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        x = self.bottleneck(e3)
        up = lambda t: F.interpolate(t, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.dec3(torch.cat((up(x), e3), dim=1))
        x = self.dec2(torch.cat((up(x), e2), dim=1))
        x = self.dec1(torch.cat((up(x), e1), dim=1))
        return img + self.head(x), {}


def build_model(name: str, model_cfg: dict) -> nn.Module:
    if name == "lut":
        return AdaptiveLUT(model_cfg["lut_size"], model_cfg["lut_n_basis"], model_cfg["lut_thumbnail_size"])
    if name == "unet":
        return SmallUNet(model_cfg["unet_base_channels"])
    raise ValueError(f"unknown model: {name!r} (expected 'lut' or 'unet')")
