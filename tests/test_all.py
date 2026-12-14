"""Checks against known reference values and exact properties.

Run from the project root:   python -m unittest discover -s tests -v
"""
import tomllib
import unittest
from pathlib import Path

import numpy as np
import torch

from fundus_enhance import color, metrics
from fundus_enhance.data import build_datasets
from fundus_enhance.degrade import degrade, illumination_field, sample_params
from fundus_enhance.models import AdaptiveLUT, SmallUNet, apply_lut, identity_lut

ROOT = Path(__file__).resolve().parent.parent


def px(r, g, b):
    return torch.tensor([r, g, b], dtype=torch.float64).view(1, 3, 1, 1)


class TestColor(unittest.TestCase):
    def test_srgb_linear_roundtrip(self):
        x = torch.linspace(0, 1, 1001, dtype=torch.float64)
        self.assertLess((color.linear_to_srgb(color.srgb_to_linear(x)) - x).abs().max().item(), 1e-6)

    def test_lab_reference_colours(self):
        # white, black, pure sRGB red (published values), and mid-grey
        cases = [((1, 1, 1), (100.0, 0.0, 0.0)), ((0, 0, 0), (0.0, 0.0, 0.0)), ((1, 0, 0), (53.24, 80.09, 67.20))]
        for rgb, lab in cases:
            got = color.srgb_to_lab(px(*rgb)).flatten().tolist()
            for g, e in zip(got, lab):
                self.assertAlmostEqual(g, e, delta=0.02, msg=f"rgb {rgb}")
        grey = color.linear_to_srgb(torch.tensor(0.18, dtype=torch.float64)).item()
        L = color.srgb_to_lab(px(grey, grey, grey))[0, 0, 0, 0].item()
        self.assertAlmostEqual(L, color.L_STAR_18_PERCENT_GREY, delta=0.01)

    def test_ciede2000_sharma_test_data(self):
        # (Lab1, Lab2, expected dE00) from Sharma, Wu, Dalal (2005), Table 1
        pairs = [
            ((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
            ((50.0, 3.1571, -77.2803), (50.0, 0.0, -82.7485), 2.8615),
            ((50.0, 2.8361, -74.0200), (50.0, 0.0, -82.7485), 3.4412),
            ((50.0, -1.3802, -84.2814), (50.0, 0.0, -82.7485), 1.0000),
            ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
            ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0009), 7.1792),
            ((50.0, 2.49, -0.001), (50.0, -2.49, 0.0011), 7.2195),
        ]
        for lab1, lab2, expected in pairs:
            got = color.delta_e2000(px(*lab1), px(*lab2)).item()
            self.assertAlmostEqual(got, expected, delta=1e-4, msg=f"{lab1} vs {lab2}")
            swapped = color.delta_e2000(px(*lab2), px(*lab1)).item()
            self.assertAlmostEqual(swapped, expected, delta=1e-4, msg="dE00 must be symmetric")


class TestMetrics(unittest.TestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        self.img = torch.rand(2, 3, 48, 48, generator=g)
        self.mask = torch.ones(2, 1, 48, 48)

    def test_identical_images(self):
        self.assertTrue((metrics.ssim(self.img, self.img, self.mask) > 1 - 1e-9).all())
        self.assertTrue((metrics.delta_e00(self.img, self.img, self.mask) < 1e-3).all())

    def test_psnr_known_value(self):
        # constant error of 0.1 everywhere -> MSE 0.01 -> PSNR exactly 20 dB
        a = torch.full((1, 3, 32, 32), 0.5)
        got = metrics.psnr_db(a + 0.1, a, torch.ones(1, 1, 32, 32)).item()
        self.assertAlmostEqual(got, 20.0, delta=1e-4)

    def test_more_noise_is_worse(self):
        g = torch.Generator().manual_seed(1)
        noise = torch.randn(self.img.shape, generator=g)
        small, large = (self.img + 0.02 * noise).clamp(0, 1), (self.img + 0.2 * noise).clamp(0, 1)
        self.assertTrue((metrics.ssim(small, self.img, self.mask) > metrics.ssim(large, self.img, self.mask)).all())
        self.assertTrue((metrics.delta_e00(small, self.img, self.mask) < metrics.delta_e00(large, self.img, self.mask)).all())

    def test_mask_excludes_pixels(self):
        pred = self.img.clone()
        pred[:, :, :, 24:] = 0.0  # ruin the right half
        left_only = torch.zeros_like(self.mask)
        left_only[:, :, :, :24] = 1.0
        self.assertTrue((metrics.psnr_db(pred, self.img, left_only) > 100).all())


class TestLUT(unittest.TestCase):
    def test_identity_lut_returns_input(self):
        img = torch.rand(2, 3, 20, 30, generator=torch.Generator().manual_seed(0))
        lut = identity_lut(9).unsqueeze(0).expand(2, -1, -1, -1, -1)
        self.assertLess((apply_lut(img, lut) - img).abs().max().item(), 1e-6)

    def test_trilinear_reproduces_affine_colour_map(self):
        # Trilinear interpolation is exact for any map that is affine in (r,g,b).
        img = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(1))
        m = torch.tensor([[0.5, 0.2, 0.0], [0.1, 0.6, 0.1], [0.0, 0.3, 0.4]])
        offset = torch.tensor([0.05, 0.02, 0.1])
        ident = identity_lut(5)
        lut = (torch.einsum("ij,jrgb->irgb", m, ident) + offset.view(3, 1, 1, 1)).unsqueeze(0)
        expected = torch.einsum("ij,bjhw->bihw", m, img) + offset.view(1, 3, 1, 1)
        self.assertLess((apply_lut(img, lut) - expected).abs().max().item(), 1e-6)

    def test_models_start_as_identity(self):
        img = torch.rand(2, 3, 64, 64, generator=torch.Generator().manual_seed(2))
        for model in (AdaptiveLUT(lut_size=9, n_basis=3, thumbnail_size=64), SmallUNet(base_channels=8)):
            out, _ = model(img)
            self.assertLess((out - img).abs().max().item(), 1e-5, msg=type(model).__name__)

    def test_lut_is_a_pure_colour_map(self):
        # Shuffling pixel positions must shuffle the output the same way.
        img = torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(3))
        lut = torch.rand(1, 3, 7, 7, 7, generator=torch.Generator().manual_seed(4))
        perm = torch.randperm(64, generator=torch.Generator().manual_seed(5))
        shuffled = img.reshape(1, 3, 64)[:, :, perm].reshape(1, 3, 8, 8)
        a = apply_lut(img, lut).reshape(1, 3, 64)[:, :, perm]
        b = apply_lut(shuffled, lut).reshape(1, 3, 64)
        self.assertLess((a - b).abs().max().item(), 1e-6)


class TestData(unittest.TestCase):
    def setUp(self):
        with open(ROOT / "configs" / "smoke.toml", "rb") as f:
            self.cfg = tomllib.load(f)

    def test_neutral_parameters_leave_image_unchanged(self):
        img = torch.rand(3, 32, 32, generator=torch.Generator().manual_seed(0))
        neutral = {"r_gain": 1.0, "b_gain": 1.0, "exposure": 1.0, "gamma": 1.0, "contrast": 1.0, "saturation": 1.0,
                   "illum_strength": 0.0, "illum_angle_rad": 0.3, "illum_center_xy": (0.5, 0.5)}
        self.assertLess((degrade(img, neutral) - img).abs().max().item(), 1e-5)

    def test_illumination_field_range(self):
        p = sample_params(np.random.default_rng(0), self.cfg["degradation"])
        field = illumination_field(40, 60, p)
        self.assertEqual(tuple(field.shape), (1, 40, 60))
        self.assertGreaterEqual(field.min().item(), 1.0 - p["illum_strength"] - 1e-6)
        self.assertLessEqual(field.max().item(), 1.0)

    def test_eval_split_is_fixed_and_train_varies(self):
        ds = build_datasets(self.cfg)
        self.assertTrue(torch.equal(ds["test"][0]["degraded"], ds["test"][0]["degraded"]))
        first = ds["train"][0]["degraded"]
        ds["train"].set_epoch(1)
        self.assertFalse(torch.equal(first, ds["train"][0]["degraded"]))
        self.assertTrue(torch.equal(ds["train"][0]["clean"], build_datasets(self.cfg)["train"][0]["clean"]))

    def test_splits_hold_different_images(self):
        ds = build_datasets(self.cfg)
        self.assertFalse(torch.equal(ds["train"][0]["clean"], ds["test"][0]["clean"]))


if __name__ == "__main__":
    unittest.main()
