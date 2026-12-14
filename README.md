# Fundus Colour Enhancement: learned 3D LUT vs U-Net

Poor-quality retinal fundus photographs (colour cast, wrong exposure, low
contrast, uneven illumination) are corrected by a neural network trained on
before/after pairs. Two approaches are compared under identical data, loss and
training code:

| | Image-adaptive 3D LUT | Residual U-Net |
|---|---|---|
| What it learns | one colour-to-colour table per image | a per-pixel correction with spatial context |
| Fixes global colour and tone errors | yes | yes |
| Fixes position-dependent errors (uneven illumination) | no, by construction | yes |
| Full-resolution behaviour | identical at any size (predicted from a thumbnail) | must be checked; can change with size |

## Status

**Pipeline complete and tested; no results on real photographs yet.**

- Unit tests pass (colour maths checked against published reference values).
- Both models train end to end on synthetic fundus-like images (smoke test).
- The training loss is a plain baseline for now: mean absolute error in sRGB
  inside the field of view. A perceptual (CIELAB) term is planned and not yet
  written.
- Not done: training and evaluation on a real fundus dataset. The results
  table below stays empty until that has been run.

## Results

| Model | Data | Resolution | PSNR (dB) | SSIM | ΔE00 |
|---|---|---|---|---|---|
| _no real-data results yet_ | | | | | |

Numbers from `configs/smoke.toml` are deliberately not listed: they come from
procedurally drawn images and say nothing about real photographs.

## How quality is measured

All metrics are computed only inside the retinal field of view, per image, and
reported as mean and SD over the held-out test split. Each is reported for the
model output **and for the untouched degraded input**, so the gain over doing
nothing is visible.

- **PSNR** (dB): pixel fidelity.
- **SSIM** (Wang et al. 2004): structural similarity.
- **ΔE00** (CIEDE2000): perceptual colour error in CIELAB, D65. About 1 is a
  just-noticeable difference. This is the primary metric and the one used for
  checkpoint selection.

## How the training pairs are made

Good-quality photographs are degraded synthetically (`fundus_enhance/degrade.py`):
white-balance and exposure errors and uneven illumination in linear light,
then tone-curve, contrast and saturation changes on encoded values.

**Limitation:** the model is trained to undo this synthetic degradation. The
parameter ranges in `configs/*.toml` are provisional and have not been
calibrated against real poor-quality photographs, and the pipeline has no blur
or artefact model. Performance on genuinely poor clinical images is untested.

## Run

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v

# smoke test (synthetic images, a few minutes on a laptop)
python -m fundus_enhance.train --config configs/smoke.toml --model lut  --out runs/smoke_lut
python -m fundus_enhance.train --config configs/smoke.toml --model unet --out runs/smoke_unet
python -m fundus_enhance.evaluate --run runs/smoke_lut --split test

# real data: put good-quality fundus photos in data/clean, then
python -m fundus_enhance.train --config configs/real.toml --model lut --out runs/real_lut
python -m fundus_enhance.evaluate --run runs/real_lut --split test
python -m fundus_enhance.evaluate --run runs/real_lut --split test --full-resolution
```

Each run directory keeps a copy of its config, the software versions, the
per-epoch history, the best checkpoint, and the evaluation JSON and figure.

## Layout

```
fundus_enhance/
  color.py     sRGB <-> linear <-> CIELAB, ΔE76, CIEDE2000
  degrade.py   synthetic degradation model
  data.py      datasets, field-of-view mask, train/val/test split
  models.py    image-adaptive 3D LUT, residual U-Net
  losses.py    training loss
  metrics.py   PSNR, SSIM, ΔE00
  train.py     training loop
  evaluate.py  held-out evaluation and comparison figure
configs/       smoke.toml (synthetic), real.toml (real photographs)
tests/         reference-value and property tests
```

## Reproducibility notes

Seeds, split and evaluation degradations are fixed by the config. Results on
Apple MPS are not guaranteed bit-identical between runs; use `device = "cpu"`
for exact reproduction.

## References

- Zeng et al. (2020). Learning Image-adaptive 3D Lookup Tables for High
  Performance Photo Enhancement in Real-time. IEEE TPAMI.
- Sharma, Wu, Dalal (2005). The CIEDE2000 color-difference formula. Color
  Research & Application.
- Wang et al. (2004). Image quality assessment: from error visibility to
  structural similarity. IEEE TIP.

Research and portfolio project. Not a medical device and not for clinical use.
