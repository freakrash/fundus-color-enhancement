"""Datasets of (degraded, clean, mask) triples.

Two sources of clean images:
  * "synthetic": procedurally drawn fundus-like images. For smoke tests ONLY --
    numbers obtained on these say nothing about real photographs.
  * "folder":    a directory of real good-quality fundus photographs.

Both go through the same degradation and masking code, so a comparison between
models never depends on which loader was used.
"""
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from torch.utils.data import Dataset

from .degrade import degrade, sample_params

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".ppm", ".bmp"}
SPLIT_IDS = {"train": 0, "val": 1, "test": 2}
SIZE_MULTIPLE = 16  # the U-Net halves the resolution three times; 16 leaves headroom


def synth_fundus(rng: np.random.Generator, size: int) -> torch.Tensor:
    """Draw one fundus-like image, (3, size, size) sRGB in [0,1]. Smoke tests only."""
    ys, xs = np.mgrid[0:size, 0:size].astype(np.float32) / size
    r = np.sqrt((xs - 0.5) ** 2 + (ys - 0.5) ** 2) / 0.48
    fov = r < 1.0

    base = np.array([0.78, 0.34, 0.13], dtype=np.float32) * rng.uniform(0.85, 1.15, size=3).astype(np.float32)
    img = base.reshape(3, 1, 1) * (1.0 - 0.35 * r**2)[None]

    disc_x = 0.5 + rng.choice([-1, 1]) * rng.uniform(0.18, 0.25)
    disc_y = 0.5 + rng.uniform(-0.05, 0.05)
    disc = np.exp(-(((xs - disc_x) ** 2 + (ys - disc_y) ** 2) / (2 * 0.035**2)))
    img = img + disc[None] * np.array([0.25, 0.45, 0.35], dtype=np.float32).reshape(3, 1, 1)
    macula = np.exp(-(((xs - (1 - disc_x)) ** 2 + (ys - 0.5) ** 2) / (2 * 0.05**2)))
    img = img * (1.0 - 0.35 * macula[None])

    vessels = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(vessels)
    for _ in range(int(rng.integers(8, 14))):
        x, y = disc_x * size, disc_y * size
        angle = rng.uniform(0, 2 * np.pi)
        width = int(rng.integers(1, max(2, size // 90) + 1))
        for _ in range(int(rng.integers(15, 40))):
            angle += rng.normal(0, 0.25)
            nx, ny = x + np.cos(angle) * size * 0.03, y + np.sin(angle) * size * 0.03
            draw.line([(x, y), (nx, ny)], fill=255, width=width)
            x, y = nx, ny
    vessels = np.asarray(vessels.filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32) / 255.0
    img = img * (1.0 - vessels[None] * np.array([0.35, 0.6, 0.5], dtype=np.float32).reshape(3, 1, 1))

    img = np.clip(img, 0, 1) * fov[None]
    return torch.from_numpy(img.astype(np.float32))


def load_image(path: Path, height: int | None) -> torch.Tensor:
    """Read an image as (3,H,W) sRGB float32 in [0,1].

    height=None keeps native resolution, centre-cropped so both sides are a
    multiple of SIZE_MULTIPLE. Otherwise the image is resized to that height,
    keeping the aspect ratio (width rounded to a multiple of SIZE_MULTIPLE).
    """
    img = Image.open(path).convert("RGB")
    w, h = img.size
    if height is None:
        new_w, new_h = w - w % SIZE_MULTIPLE, h - h % SIZE_MULTIPLE
        left, top = (w - new_w) // 2, (h - new_h) // 2
        img = img.crop((left, top, left + new_w, top + new_h))
    else:
        assert height % SIZE_MULTIPLE == 0, f"height must be a multiple of {SIZE_MULTIPLE}"
        new_w = max(SIZE_MULTIPLE, round(w * height / h / SIZE_MULTIPLE) * SIZE_MULTIPLE)
        img = img.resize((new_w, height), Image.LANCZOS)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).contiguous()


def split_paths(root: Path, fractions: dict, seed: int) -> dict:
    """Deterministic train/val/test split of the image files under root.

    NOTE: this splits by FILE. If a dataset has several images per patient,
    split by patient instead, or the test score is optimistic (leakage).
    """
    paths = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTENSIONS)
    assert len(paths) >= 3, f"need at least 3 images under {root}, found {len(paths)}"
    total = fractions["train"] + fractions["val"] + fractions["test"]
    assert abs(total - 1.0) < 1e-6, f"split fractions sum to {total}, not 1"
    order = np.random.default_rng(seed).permutation(len(paths))
    n_val = max(1, round(len(paths) * fractions["val"]))
    n_test = max(1, round(len(paths) * fractions["test"]))
    n_train = len(paths) - n_val - n_test
    assert n_train >= 1, "split leaves no training images"
    idx = {"train": order[:n_train], "val": order[n_train : n_train + n_val], "test": order[n_train + n_val :]}
    out = {k: [paths[i] for i in v] for k, v in idx.items()}
    assert not (set(out["train"]) & set(out["val"]) or set(out["train"]) & set(out["test"]) or set(out["val"]) & set(out["test"]))
    return out


class PairedFundus(Dataset):
    """Yields {"degraded", "clean", "mask"} for one split.

    * val/test: the degradation of image i is fixed (same every epoch, every run).
    * train:    a fresh degradation each epoch; call set_epoch() before each one.
    """

    def __init__(self, split: str, seed: int, data_cfg: dict, degradation_cfg: dict, paths=None, n_synthetic=None, height=None):
        assert (paths is None) != (n_synthetic is None), "give exactly one of paths / n_synthetic"
        self.split, self.seed, self.paths, self.n_synthetic = split, seed, paths, n_synthetic
        self.height = height
        self.fov_threshold = data_cfg["fov_threshold"]
        self.degradation_cfg = degradation_cfg
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.n_synthetic if self.paths is None else len(self.paths)

    def __getitem__(self, i: int) -> dict:
        split_id = SPLIT_IDS[self.split]
        if self.paths is None:
            clean = synth_fundus(np.random.default_rng([self.seed, split_id, i, 0]), self.height)
        else:
            clean = load_image(self.paths[i], self.height)
        epoch = self.epoch if self.split == "train" else 0
        params = sample_params(np.random.default_rng([self.seed, split_id, i, 1, epoch]), self.degradation_cfg)
        # Field of view: the circular retina area. Outside it the photo is black
        # and carries no information, so loss and metrics ignore it.
        mask = (clean.max(dim=0, keepdim=True).values > self.fov_threshold).float()
        assert mask.mean() > 0.05, f"FOV mask almost empty for item {i}; check fov_threshold"
        degraded = degrade(clean, params) * mask
        return {"degraded": degraded, "clean": clean, "mask": mask}


def build_datasets(cfg: dict, full_resolution: bool = False) -> dict:
    """Build train/val/test datasets from the config.

    full_resolution=True loads folder images at native size (evaluation only).
    """
    data_cfg, seed = cfg["data"], cfg["seed"]
    height = None if full_resolution else data_cfg["train_height"]
    if data_cfg["source"] == "synthetic":
        assert not full_resolution, "synthetic images have no native resolution; set height via config"
        return {
            s: PairedFundus(s, seed, data_cfg, cfg["degradation"], n_synthetic=data_cfg["n_synthetic"][s], height=height)
            for s in SPLIT_IDS
        }
    if data_cfg["source"] == "folder":
        paths = split_paths(Path(data_cfg["root"]), data_cfg["split_fractions"], seed)
        return {s: PairedFundus(s, seed, data_cfg, cfg["degradation"], paths=paths[s], height=height) for s in SPLIT_IDS}
    raise ValueError(f"unknown data.source: {data_cfg['source']!r}")
