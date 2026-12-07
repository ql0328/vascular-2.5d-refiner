"""Fine-tune the original AGUnet checkpoint on one mini-cube and assess another.

Reference masks were annotated by an expert in the research team.
Cube 02 is used for model selection and is not an independent test set.
Install the dependencies in requirements.txt before running.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UpConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=2), nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.up(x)


class AttentionBlock(nn.Module):
    def __init__(self, F_g, F_l, n_coefficients):
        super().__init__()
        self.W_gate = nn.Sequential(nn.Conv2d(F_g, n_coefficients, 1), nn.BatchNorm2d(n_coefficients))
        self.W_x = nn.Sequential(nn.Conv2d(F_l, n_coefficients, 1), nn.BatchNorm2d(n_coefficients))
        self.psi = nn.Sequential(nn.Conv2d(n_coefficients, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate, skip_connection):
        return skip_connection * self.psi(self.relu(self.W_gate(gate) + self.W_x(skip_connection)))


class AttentionUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.MaxPool = nn.MaxPool2d(2)
        self.Conv1 = ConvBlock(3, 64)
        self.Conv2 = ConvBlock(64, 128)
        self.Conv3 = ConvBlock(128, 256)
        self.Conv4 = ConvBlock(256, 512)
        self.Conv5 = ConvBlock(512, 1024)
        self.Up5 = UpConv(1024, 512)
        self.Att5 = AttentionBlock(512, 512, 256)
        self.UpConv5 = ConvBlock(1024, 512)
        self.Up4 = UpConv(512, 256)
        self.Att4 = AttentionBlock(256, 256, 128)
        self.UpConv4 = ConvBlock(512, 256)
        self.Up3 = UpConv(256, 128)
        self.Att3 = AttentionBlock(128, 128, 64)
        self.UpConv3 = ConvBlock(256, 128)
        self.Up2 = UpConv(128, 64)
        self.Att2 = AttentionBlock(64, 64, 32)
        self.UpConv2 = ConvBlock(128, 64)
        self.Conv = nn.Conv2d(64, 1, 1)

    def forward(self, x):
        e1 = self.Conv1(x)
        e2 = self.Conv2(self.MaxPool(e1))
        e3 = self.Conv3(self.MaxPool(e2))
        e4 = self.Conv4(self.MaxPool(e3))
        e5 = self.Conv5(self.MaxPool(e4))
        u5 = self.Up5(e5)
        d5 = self.UpConv5(torch.cat((self.Att5(u5, e4), u5), 1))
        u4 = self.Up4(d5)
        d4 = self.UpConv4(torch.cat((self.Att4(u4, e3), u4), 1))
        u3 = self.Up3(d4)
        d3 = self.UpConv3(torch.cat((self.Att3(u3, e2), u3), 1))
        u2 = self.Up2(d3)
        d2 = self.UpConv2(torch.cat((self.Att2(u2, e1), u2), 1))
        return self.Conv(d2)


def files(raw_root: Path, mask_root: Path, cube: int):
    rdir = raw_root / f"MKB2Bin4{cube:02d}"
    raws = sorted(rdir.glob("*.tif"))
    masks = sorted(mask_root.glob(f"MKB2Bin4All{cube:02d}.view*.tif"))
    if len(raws) != 384 or len(masks) != 384:
        raise ValueError(f"Expected 384 paired slices in cube {cube}, got {len(raws)} raw and {len(masks)} masks")
    return raws, masks


def image3(raws, index, size):
    planes = [tifffile.imread(raws[min(max(index + delta, 0), len(raws) - 1)])
              for delta in (-1, 0, 1)]
    x = np.stack(planes, 0).astype(np.float32)
    # Original notebook scales each image by its maximum. A shared triplet maximum
    # preserves relative intensity between the three neighboring slices.
    maximum = float(x.max())
    if maximum > 0:
        x /= maximum
    return np.stack([cv2.resize(p, (size, size), interpolation=cv2.INTER_AREA) for p in x], 0)


def target(masks, index, size):
    m = tifffile.imread(masks[index])
    if m.ndim != 2 or not np.isin(np.unique(m), [0, 1]).all():
        raise ValueError(f"Unexpected mask values or shape in {masks[index]}")
    return cv2.resize(m, (size, size), interpolation=cv2.INTER_NEAREST)[None].astype(np.float32)


class SliceDataset(Dataset):
    def __init__(self, raws, masks, indices, size, augment=False):
        self.raws, self.masks, self.indices, self.size, self.augment = raws, masks, indices, size, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = self.indices[item]
        x, y = image3(self.raws, index, self.size), target(self.masks, index, self.size)
        if self.augment:
            if random.random() < 0.5:
                x, y = x[:, :, ::-1], y[:, :, ::-1]
            if random.random() < 0.5:
                x, y = x[:, ::-1, :], y[:, ::-1, :]
            k = random.randrange(4)
            x, y = np.rot90(x, k, axes=(1, 2)), np.rot90(y, k, axes=(1, 2))
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy()), index


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    intersection = (p * y).sum(dim=(1, 2, 3))
    dice_loss = 1 - ((2 * intersection + 1) / (p.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3)) + 1)).mean()
    return bce + dice_loss


def aggregate_counts(pred, truth):
    p = pred.astype(bool)
    t = truth.astype(bool)
    return int((p & t).sum()), int(p.sum()), int(t.sum())


def metrics(tp, predicted, given):
    return {
        "dice": float((2 * tp / (predicted + given)) if predicted + given else 1.0),
        "precision": float(tp / predicted if predicted else 0.0),
        "recall": float(tp / given if given else 0.0),
        "iou": float(tp / (predicted + given - tp) if predicted + given - tp else 1.0),
    }


@torch.no_grad()
def evaluate(model, loader, device, return_predictions=False):
    model.eval()
    total_loss = 0.0
    counts = np.zeros(3, dtype=np.int64)
    predictions = {}
    for x, y, indexes in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += float(loss_fn(logits, y)) * len(x)
        p = (torch.sigmoid(logits) >= 0.5).cpu().numpy()[:, 0]
        t = y.cpu().numpy()[:, 0]
        for j, index in enumerate(indexes.tolist()):
            counts += aggregate_counts(p[j], t[j])
            if return_predictions:
                predictions[index] = p[j].astype(np.uint8)
    result = {"loss": total_loss / len(loader.dataset), **metrics(*counts)}
    return result, predictions


def train_epoch(model, loader, optimizer, scaler, device):
    model.train()
    total_loss = 0.0
    for x, y, _ in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            loss = loss_fn(model(x), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += float(loss.detach()) * len(x)
    return total_loss / len(loader.dataset)


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def plot_loss(history, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    epochs = [h["epoch"] for h in history]
    ax.plot(epochs, [h["train_loss"] for h in history], "o-", label="Cube 01 training")
    ax.plot(epochs, [h["validation_loss"] for h in history], "o-", label="Cube 02 validation")
    ax.set(xlabel="Epoch", ylabel="BCE + soft Dice loss", title="2.5D AGUnet fine-tuning")
    ax.set_xticks(epochs)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "loss_curve.png", dpi=180)
    plt.close(fig)


def plot_comparison(raws, masks, baseline, trained, size, out):
    fractions = np.array([np.count_nonzero(tifffile.imread(p)) for p in masks])
    eligible = np.flatnonzero(fractions > 0)
    ranked = eligible[np.argsort(fractions[eligible])]
    positions = np.linspace(0.1, 0.9, 5)
    selected = [int(ranked[min(int(q * (len(ranked) - 1)), len(ranked) - 1)]) for q in positions]
    fig, axes = plt.subplots(len(selected), 4, figsize=(12, 14), constrained_layout=True)
    for row, index in enumerate(selected):
        raw = image3(raws, index, size)[1]
        label = target(masks, index, size)[0]
        b = baseline[index]
        p = trained[index]
        for col, im in enumerate((raw, label, b, p)):
            axes[row, col].imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            axes[row, col].axis("off")
        base_score = metrics(*aggregate_counts(b, label))["dice"]
        new_score = metrics(*aggregate_counts(p, label))["dice"]
        axes[row, 0].set_ylabel(f"Slice {index:03d}\nmask pixels {fractions[index]:,}", fontsize=10)
        axes[row, 2].set_xlabel(f"Dice {base_score:.3f}")
        axes[row, 3].set_xlabel(f"Dice {new_score:.3f}")
    for ax, title in zip(axes[0], ("Raw center slice", "Given mask", "Original checkpoint", "Fine-tuned 2.5D")):
        ax.set_title(title, fontsize=12)
    fig.suptitle("Validation cube 02: slices selected by mask area quantiles", fontsize=14)
    fig.savefig(out / "representative_slices.png", dpi=150)
    plt.close(fig)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--mask-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--train-stride", type=int, default=2)
    parser.add_argument("--val-stride", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_raws, train_masks = files(args.raw_root, args.mask_root, 1)
    val_raws, val_masks = files(args.raw_root, args.mask_root, 2)
    train_indices = list(range(0, 384, args.train_stride))
    val_indices = list(range(0, 384, args.val_stride))
    train_loader = DataLoader(SliceDataset(train_raws, train_masks, train_indices, args.size, augment=True),
                              batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(SliceDataset(val_raws, val_masks, val_indices, args.size),
                            batch_size=args.batch_size, shuffle=False, num_workers=0)
    full_loader = DataLoader(SliceDataset(val_raws, val_masks, list(range(384)), args.size),
                             batch_size=args.batch_size, shuffle=False, num_workers=0)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = AttentionUNet()
    model.load_state_dict(state, strict=True)
    model.to(device)
    print(f"device={device}; checkpoint strict load succeeded; train={len(train_indices)}; validation={len(val_indices)}", flush=True)
    baseline_result, baseline_predictions = evaluate(model, full_loader, device, return_predictions=True)
    print(f"baseline full cube 02: {baseline_result}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    best_dice = -1.0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, optimizer, scaler, device)
        validation, _ = evaluate(model, val_loader, device)
        record = {"epoch": epoch, "train_loss": train_loss,
                  "validation_loss": validation["loss"], "validation_dice": validation["dice"]}
        history.append(record)
        print(f"epoch {epoch}/{args.epochs}: {record}; elapsed={time.time()-t0:.1f}s", flush=True)
        if validation["dice"] > best_dice:
            best_dice = validation["dice"]
            torch.save({"model_state_dict": model.state_dict(), "epoch": epoch,
                        "validation_dice": best_dice}, args.out / "best_finetuned_agunet_25d.pth")
        plot_loss(history, args.out)
        with (args.out / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
    best = torch.load(args.out / "best_finetuned_agunet_25d.pth", map_location="cpu", weights_only=True)
    model.load_state_dict(best["model_state_dict"])
    full_result, full_predictions = evaluate(model, full_loader, device, return_predictions=True)
    selected = plot_comparison(val_raws, val_masks, baseline_predictions, full_predictions, args.size, args.out)
    config = {
        "source_checkpoint": args.checkpoint.name, "source_checkpoint_sha256": sha256(args.checkpoint),
        "architecture": "original AGUnet; strict checkpoint load; 3 channels changed from replicated center slice to neighboring slices [-1, 0, +1]",
        "training_cube": "MKB2Bin401", "validation_cube": "MKB2Bin402",
        "training_indices": train_indices, "validation_indices": val_indices,
        "full_evaluation_indices": list(range(384)), "input_size": args.size,
        "batch_size": args.batch_size, "epochs": args.epochs, "learning_rate": args.lr,
        "optimizer": "AdamW", "loss": "BCEWithLogits + soft Dice", "threshold": 0.5,
        "normalization": "shared per-triplet maximum", "resize_raw": "area", "resize_mask": "nearest",
        "augmentation": "random horizontal/vertical flips and 90-degree rotations",
        "best_epoch": best["epoch"], "baseline_full_cube02": baseline_result,
        "finetuned_full_cube02": full_result, "representative_slice_indices": selected,
        "training_runtime_seconds": round(time.time() - t0, 1),
        "compute_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "caveat": "Images originate from the paper raw data, with masks annotated by an expert in the research team. Cube 02 is used for model selection, not independent testing; both cubes appear to come from the same specimen. The authors confirm the original checkpoint was not trained on these two mini-cubes; a sample-level original-training manifest is not included.",
        "software": {"python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda},
    }
    (args.out / "run_summary.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"FINISHED best_epoch={best['epoch']} full_cube02={full_result} output={args.out}", flush=True)


if __name__ == "__main__":
    main()
