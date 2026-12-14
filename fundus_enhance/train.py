"""Train one model.

    python -m fundus_enhance.train --config configs/smoke.toml --model lut --out runs/smoke_lut

--model is the experimental variable (lut vs unet) so it is a required
argument. Everything else is read from the config file, which is copied into
the run directory together with the software versions.
"""
import argparse
import json
import platform
import shutil
import tomllib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import build_datasets
from .losses import enhancement_loss
from .metrics import HIGHER_IS_BETTER, METRICS
from .models import build_model, lut_regularizers


def load_config(path: Path) -> dict:
    with open(path, "rb") as f:
        return tomllib.load(f)


def get_device(name: str) -> torch.device:
    if name == "mps":
        assert torch.backends.mps.is_available(), "config asks for mps but it is not available"
    elif name == "cuda":
        assert torch.cuda.is_available(), "config asks for cuda but it is not available"
    elif name != "cpu":
        raise ValueError(f"unknown device {name!r}")
    return torch.device(name)


@torch.no_grad()
def evaluate_loader(model, loader, device) -> dict:
    """Per-image metrics for the model output AND for the untouched degraded input.

    The input row is the "do nothing" baseline: a model is only useful by the
    margin it beats that row.
    """
    model.eval()
    rows = {"input": {k: [] for k in METRICS}, "output": {k: [] for k in METRICS}}
    for batch in loader:
        degraded, clean, mask = (batch[k].to(device) for k in ("degraded", "clean", "mask"))
        pred, _ = model(degraded)
        for name, fn in METRICS.items():
            rows["input"][name] += fn(degraded, clean, mask).tolist()
            rows["output"][name] += fn(pred, clean, mask).tolist()
    return rows


def summarize(rows: dict) -> dict:
    """mean, sample SD and n for every metric."""
    out = {}
    for who, metrics in rows.items():
        out[who] = {}
        for name, values in metrics.items():
            v = np.asarray(values, dtype=np.float64)
            assert np.isfinite(v).all(), f"non-finite {name} for {who}"
            out[who][name] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": len(v)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--model", choices=["lut", "unet"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tcfg = cfg["train"]
    torch.manual_seed(cfg["seed"])
    device = get_device(tcfg["device"])

    args.out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    shutil.copy(args.config, args.out / "config.toml")
    (args.out / "run_info.json").write_text(json.dumps({
        "model": args.model, "seed": cfg["seed"], "device": str(device),
        "torch": torch.__version__, "numpy": np.__version__, "python": platform.python_version(),
        "platform": platform.platform(),
    }, indent=2))

    datasets = build_datasets(cfg)
    train_loader = DataLoader(datasets["train"], batch_size=tcfg["batch_size"], shuffle=True,
                              generator=torch.Generator().manual_seed(cfg["seed"]), num_workers=0)
    val_loader = DataLoader(datasets["val"], batch_size=tcfg["batch_size"], shuffle=False, num_workers=0)

    model = build_model(args.model, cfg["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=tcfg["learning_rate"])
    select = tcfg["select_metric"]
    sign = 1.0 if HIGHER_IS_BETTER[select] else -1.0
    best_score, history = -float("inf"), []

    for epoch in range(tcfg["epochs"]):
        datasets["train"].set_epoch(epoch)
        model.train()
        losses = []
        for batch in train_loader:
            degraded, clean, mask = (batch[k].to(device) for k in ("degraded", "clean", "mask"))
            pred, aux = model(degraded)
            loss = enhancement_loss(pred, clean, mask, cfg["loss"])
            if "lut" in aux:
                smooth, mono = lut_regularizers(aux["lut"])
                loss = loss + cfg["loss"]["lut_smooth_weight"] * smooth + cfg["loss"]["lut_monotonicity_weight"] * mono
            assert torch.isfinite(loss), f"loss became {loss.item()} at epoch {epoch}"
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        val = summarize(evaluate_loader(model, val_loader, device))
        record = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val": val}
        history.append(record)
        score = sign * val["output"][select]["mean"]
        if score > best_score:
            best_score = score
            torch.save({"model": args.model, "state_dict": model.state_dict(), "epoch": epoch}, args.out / "best.pt")
        o, i = val["output"], val["input"]
        print(f"epoch {epoch:3d}  loss {record['train_loss']:.4f}  "
              f"val PSNR {o['psnr_db']['mean']:.2f} dB (input {i['psnr_db']['mean']:.2f})  "
              f"SSIM {o['ssim']['mean']:.4f} (input {i['ssim']['mean']:.4f})  "
              f"dE00 {o['delta_e00']['mean']:.2f} (input {i['delta_e00']['mean']:.2f})", flush=True)
        (args.out / "history.json").write_text(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
