"""Apply the published 2.5D AGUnet checkpoint to an ordered TIFF stack."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import tifffile
import torch

from train_and_evaluate import AttentionUNet, image3, sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="One ordered raw TIFF volume")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model-size", type=int, default=256)
    parser.add_argument("--output-grid", choices=("native", "model"), default="native")
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        parser.error("threshold must be between 0 and 1")
    if args.model_size != 256:
        parser.error("This checkpoint was trained at 256 x 256; use --model-size 256")
    paths = sorted(args.input_dir.glob("*.tif"))
    if not paths:
        parser.error(f"No TIFF files found in {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        raise ValueError("Expected the published fine-tuned checkpoint with model_state_dict")
    model = AttentionUNet().to(device)
    model.load_state_dict(saved["model_state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        for index, path in enumerate(paths):
            x = torch.from_numpy(image3(paths, index, args.model_size)[None]).to(device)
            probability = torch.sigmoid(model(x))[0, 0].cpu().numpy()
            mask = (probability >= args.threshold).astype(np.uint8)
            if args.output_grid == "native":
                shape = tifffile.imread(path).shape
                if len(shape) != 2:
                    raise ValueError(f"Expected a 2D TIFF: {path}")
                mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
            tifffile.imwrite(args.output_dir / path.name, mask, compression="zlib")
            if (index + 1) % 50 == 0 or index + 1 == len(paths):
                print(f"Predicted {index + 1}/{len(paths)} slices", flush=True)
    manifest = {
        "checkpoint_filename": args.checkpoint.name,
        "checkpoint_sha256": sha256(args.checkpoint),
        "source_stack_name": args.input_dir.name,
        "slice_count": len(paths),
        "neighbor_offsets": [-1, 0, 1],
        "boundary_mode": "replicate",
        "normalization": "shared per-triplet maximum",
        "model_input_size": [args.model_size, args.model_size],
        "threshold": args.threshold,
        "output_grid": args.output_grid,
        "native_grid_interpolation": "nearest" if args.output_grid == "native" else None,
        "postprocessing": "none",
        "output_values": [0, 1],
    }
    (args.output_dir / "inference_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
