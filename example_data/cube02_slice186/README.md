# Example file guide

| File/location | Content |
| --- | --- |
| `raw/` | Cube 02 raw slices 185–187, each 384 × 384 pixels |
| `mask/given_mask_186.tif` | Expert-annotated central-slice reference, binary values 0 and 1 |
| `predicted/*.tif` | Corresponding predictions at 256 × 256, binary values 0 and 1 |
| `predicted/inference_manifest.json` | Checkpoint identity and inference settings |

Only slice 186 has its full original neighboring context. The two outer predictions use replicated boundary slices. For commands, provenance, validation interpretation, and pending data availability, see the [repository README](../../README.md).
