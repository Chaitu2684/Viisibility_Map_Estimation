"""
train.py  -  train the image -> distortion-map network on TID2013.

Examples (run from the project root):
    # 1) sanity check: the model should overfit 8 images (loss -> near 0)
    .venv\\Scripts\\python.exe SRC\\train.py --overfit 8 --epochs 30 --name overfit

    # 2) real training, U-Net style (with skip connections)
    .venv\\Scripts\\python.exe SRC\\train.py --epochs 30 --name unet_l1

    # 3) ablation: plain autoencoder without skips
    .venv\\Scripts\\python.exe SRC\\train.py --epochs 30 --no_skips --name cae_l1

    # 4) different loss: L1 + SSIM
    .venv\\Scripts\\python.exe SRC\\train.py --epochs 30 --loss l1ssim --name unet_l1ssim

Outputs (in <project>/checkpoints/<name>/):
    best.pt, last.pt     model checkpoints (best = lowest validation L1)
    history.csv          per-epoch numbers
    viz_epochXXX.png     rows of [input | ground-truth map | predicted map]
"""
import argparse
import csv
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Subset

from dataset import get_loaders
from model import MapCAE, count_params

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)


# ----------------------------------------------------------------- losses
def gaussian_window(size=11, sigma=1.5, device="cpu"):
    coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]            # (1, 1, size, size)


def ssim_loss(pred, target, window):
    """1 - mean SSIM between two single-channel maps with values in [0, 1]."""
    pad = window.shape[-1] // 2
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    mu_x = F.conv2d(pred, window, padding=pad)
    mu_y = F.conv2d(target, window, padding=pad)
    sxx = F.conv2d(pred * pred, window, padding=pad) - mu_x ** 2
    syy = F.conv2d(target * target, window, padding=pad) - mu_y ** 2
    sxy = F.conv2d(pred * target, window, padding=pad) - mu_x * mu_y
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / \
               ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return 1.0 - ssim_map.mean()


def make_loss(kind, device):
    window = gaussian_window(device=device)

    def loss_fn(pred, target):
        l1 = F.l1_loss(pred, target)
        if kind == "l1":
            return l1
        if kind == "l1ssim":
            return l1 + 0.5 * ssim_loss(pred, target, window)
        raise ValueError(kind)
    return loss_fn


# ------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(model, loader, device):
    """Map-level L1 / MSE plus score-level SROCC (mean predicted map vs MOS)."""
    model.eval()
    l1_sum = mse_sum = 0.0
    n = 0
    pooled, moss = [], []
    for x, y, mos in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x)
        l1_sum += (pred - y).abs().mean(dim=(1, 2, 3)).sum().item()
        mse_sum += ((pred - y) ** 2).mean(dim=(1, 2, 3)).sum().item()
        pooled.extend(pred.mean(dim=(1, 2, 3)).cpu().tolist())
        moss.extend(mos.tolist())
        n += x.size(0)
    pooled, moss = np.array(pooled), np.array(moss)
    ok = ~np.isnan(moss)
    srocc = float("nan")
    if ok.sum() > 2:
        srocc = float(spearmanr(pooled[ok], moss[ok])[0])
    return {"val_l1": l1_sum / n, "val_mse": mse_sum / n, "srocc": srocc}


@torch.no_grad()
def save_viz(model, dataset, device, path, n=3):
    """Rows of [input | ground truth | prediction], maps stretched to the GT maximum."""
    model.eval()
    idxs = np.linspace(0, len(dataset) - 1, n).astype(int)
    rows = []
    for i in idxs:
        x, y, _ = dataset[int(i)]
        pred = model(x[None].to(device))[0, 0].cpu().numpy()
        gt = y[0].numpy()
        scale = max(float(gt.max()), 1e-6)
        to_rgb = lambda m: np.repeat(
            (np.clip(m / scale, 0, 1) * 255).astype(np.uint8)[..., None], 3, axis=2)
        img = (x.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        rows.append(np.hstack([img, to_rgb(gt), to_rgb(pred)]))
    Image.fromarray(np.vstack(rows)).save(path)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--crop", type=int, default=128)
    ap.add_argument("--crops_per_image", type=int, default=2,
                    help="random crops per image per epoch (lower = faster epochs)")
    ap.add_argument("--loss", choices=["l1", "l1ssim"], default="l1")
    ap.add_argument("--no_skips", action="store_true",
                    help="plain autoencoder without skip connections")
    ap.add_argument("--base", type=int, default=32, help="channels in first stage")
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--val_subset", type=int, default=0,
                    help="validate on this many evenly spaced val images (0 = all)")
    ap.add_argument("--overfit", type=int, default=0,
                    help="sanity mode: train on only N images, skip validation")
    ap.add_argument("--viz_every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--name", default="run")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "| GPU:" if device.type == "cuda" else "",
          torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    if device.type == "cpu":
        print("Note: training on CPU is slow. Consider --crops_per_image 1, "
              "--val_subset 60, or a free GPU on Colab/Kaggle.")

    out_dir = os.path.join(PROJECT, "checkpoints", args.name)
    os.makedirs(out_dir, exist_ok=True)

    train_loader, val_loader, _, info = get_loaders(
        batch_size=args.batch_size, crop=args.crop,
        crops_per_image=args.crops_per_image, num_workers=args.num_workers,
        seed=args.seed)
    print("Train refs:", info["train_refs"], "| Val refs:", info["val_refs"])

    if args.overfit > 0:
        idx = list(range(args.overfit)) * 8
        train_loader = DataLoader(Subset(train_loader.dataset, idx),
                                  batch_size=min(8, args.overfit), shuffle=True)
        print(f"OVERFIT MODE: training on {args.overfit} images only")

    val_ds = val_loader.dataset
    if args.val_subset > 0:
        sub = np.linspace(0, len(val_ds) - 1, args.val_subset).astype(int).tolist()
        val_loader = DataLoader(Subset(val_ds, sub), batch_size=4, shuffle=False)

    model = MapCAE(base=args.base, use_skips=not args.no_skips).to(device)
    print(f"Model: use_skips={not args.no_skips}, parameters: {count_params(model):,}")

    loss_fn = make_loss(args.loss, device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history_path = os.path.join(out_dir, "history.csv")
    with open(history_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_l1", "val_mse",
                                "srocc", "lr", "seconds"])

    best = math.inf
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        total, count = 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device), y.to(device)
            pred = model(x)
            loss = loss_fn(pred, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * x.size(0)
            count += x.size(0)
        train_loss = total / count
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        if args.overfit > 0:
            metrics = {"val_l1": float("nan"), "val_mse": float("nan"),
                       "srocc": float("nan")}
        else:
            metrics = evaluate(model, val_loader, device)

        secs = time.time() - t0
        print(f"epoch {epoch:3d}/{args.epochs} | train {train_loss:.5f} | "
              f"val L1 {metrics['val_l1']:.5f} | val MSE {metrics['val_mse']:.5f} | "
              f"SROCC {metrics['srocc']:+.3f} | lr {lr_now:.2e} | {secs:.0f}s")

        with open(history_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, train_loss, metrics["val_l1"],
                                    metrics["val_mse"], metrics["srocc"],
                                    lr_now, round(secs, 1)])

        ckpt = {"model": model.state_dict(), "epoch": epoch, "args": vars(args),
                "metrics": metrics}
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        if args.overfit == 0 and metrics["val_l1"] < best:
            best = metrics["val_l1"]
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))

        if epoch % args.viz_every == 0 or epoch == args.epochs:
            viz_ds = train_loader.dataset if args.overfit > 0 else val_ds
            if args.overfit > 0:
                viz_ds = train_loader.dataset.dataset   # underlying (train) dataset
            save_viz(model, viz_ds, device,
                     os.path.join(out_dir, f"viz_epoch{epoch:03d}.png"))

    print(f"Done. Outputs in {out_dir}")


if __name__ == "__main__":
    main()