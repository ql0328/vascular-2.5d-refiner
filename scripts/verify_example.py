"""Verify checkpoint compatibility and the bundled center-slice prediction."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import tifffile
import torch

from train_and_evaluate import AttentionUNet, image3


def main():
    root = Path(__file__).resolve().parents[1]
    sample = root / "example_data" / "cube02_slice186"
    paths = sorted((sample / "raw").glob("*.tif"))
    if len(paths) != 3 or "view186" not in paths[1].name:
        raise AssertionError("Expected the ordered raw 185/186/187 triplet")
    checkpoint = root / "models" / "best_finetuned_agunet_25d.pth"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = AttentionUNet()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        x = torch.from_numpy(image3(paths, 1, 256)[None])
        actual = (torch.sigmoid(model(x))[0, 0].numpy() >= 0.5).astype(np.uint8)
    expected_path = sample / "predicted" / paths[1].name
    expected = tifffile.imread(expected_path)
    if not np.array_equal(actual, expected):
        difference = int(np.count_nonzero(actual != expected))
        raise AssertionError(f"Center prediction differs in {difference} pixels")
    digest = hashlib.sha256(expected_path.read_bytes()).hexdigest()
    print(f"PASS: strict checkpoint load and center prediction; SHA-256 {digest}")


if __name__ == "__main__":
    main()
