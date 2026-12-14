"""Evaluate a trained run on a held-out split and save numbers plus a figure.

    python -m fundus_enhance.evaluate --run runs/smoke_lut --split test
    python -m fundus_enhance.evaluate --run runs/real_lut --split test --full-resolution

--full-resolution evaluates folder images at their native size instead of the
training size. This is the test of "does it hold up on full-size images".
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from .data import build_datasets
from .models import build_model
from .train import evaluate_loader, get_device, load_config, summarize


def save_figure(model, dataset, device, n_images: int, path: Path):
    n = min(n_images, len(dataset))
    fig, axes = plt.subplots(n, 3, figsize=(9, 3 * n), squeeze=False)
    model.eval()
    for row in range(n):
        item = dataset[row]
        with torch.no_grad():
            pred, _ = model(item["degraded"].unsqueeze(0).to(device))
        pred = (pred[0].cpu().clamp(0, 1) * item["mask"])
        for col, (title, img) in enumerate((("degraded input", item["degraded"]), ("model output", pred), ("clean target", item["clean"]))):
            axes[row, col].imshow(img.permute(1, 2, 0).numpy())
            axes[row, col].set_axis_off()
            if row == 0:
                axes[row, col].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--full-resolution", action="store_true")
    ap.add_argument("--figure-images", type=int, default=4, help="rows in the comparison figure (display only)")
    args = ap.parse_args()

    cfg = load_config(args.run / "config.toml")
    device = get_device(cfg["train"]["device"])
    ckpt = torch.load(args.run / "best.pt", map_location="cpu", weights_only=True)
    model = build_model(ckpt["model"], cfg["model"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    dataset = build_datasets(cfg, full_resolution=args.full_resolution)[args.split]
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    summary = summarize(evaluate_loader(model, loader, device))

    tag = f"{args.split}{'_fullres' if args.full_resolution else ''}"
    result = {"model": ckpt["model"], "checkpoint_epoch": ckpt["epoch"], "split": args.split,
              "full_resolution": args.full_resolution, "data_source": cfg["data"]["source"], "metrics": summary}
    (args.run / f"results_{tag}.json").write_text(json.dumps(result, indent=2))
    save_figure(model, dataset, device, args.figure_images, args.run / f"figure_{tag}.png")

    print(f"{ckpt['model']} on {args.split} ({cfg['data']['source']} data, n={summary['output']['psnr_db']['n']})")
    for name in summary["output"]:
        o, i = summary["output"][name], summary["input"][name]
        sd = lambda d: f"{d['sd']:.3f}" if d["sd"] is not None else "n/a"
        print(f"  {name:10s} output {o['mean']:.3f} (SD {sd(o)})   input {i['mean']:.3f} (SD {sd(i)})")


if __name__ == "__main__":
    main()
