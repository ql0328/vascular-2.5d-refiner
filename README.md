# vascular-2.5d-refiner

Code and weights for a 2.5D attention-gated U-Net vascular segmentation refinement workflow on synchrotron X-ray microtomography slices. The input is the previous, current, and next raw slice; the output is a binary mask for the current slice. The CNN scripts cover the refinement stage; the companion Fig. S1 graph analysis is linked below. It does not implement inpainting, expansion-based reconnection, cross-slice continuity filtering, binning, or surface generation.

Repository: https://github.com/ql0328/vascular-2.5d-refiner. This publication version includes the CNN workflow, model weights, an expert-annotated inference example, and the companion Fig. S1 analysis. Archive identifiers and complete-data deposit links will be added when available.

## Files

| Path | Purpose |
| --- | --- |
| `scripts/train_and_evaluate.py` | Exact fine-tuning and cube 02 validation workflow |
| `scripts/infer.py` | Inference on an ordered TIFF stack |
| `models/AGUnet_Model00_N2000.pth` | Author-trained 2D checkpoint used for initialization |
| `models/best_finetuned_agunet_25d.pth` | Best checkpoint from the 20-epoch run |
| `results/` | Loss curve, validation comparisons, epoch history and run metadata |
| `example_data/cube02_slice186/` | Three raw slices, expert-annotated center mask and predicted masks |
| `docs/MODEL_AND_METHODS.md` | Detailed architecture, numerical settings, checkpoints, and validation |
| `analysis/fig_s1/` | Portable eight-panel plotting notebook, per-segment measurements, scaling metadata and figures |

The two model files are tracked with Git LFS. Install Git LFS before cloning or pushing this repository. Checkpoint identities and the Fig. S1 analysis file checksums are recorded in `CHECKSUMS.sha256`.

## Requirements

Python 3.10, PyTorch 2.6, NumPy, OpenCV, tifffile, and Matplotlib. The recorded run used an NVIDIA GeForce RTX 4060 Laptop GPU with CUDA 12.6. A compatible PyTorch build must be installed for the local platform. `requirements.txt` records the Python package versions used.

## Installation and example verification

Clone the repository with Git LFS installed, then download the weights:

```bash
git clone https://github.com/ql0328/vascular-2.5d-refiner.git
cd vascular-2.5d-refiner
git lfs pull
python -m venv .venv
```

Activate `.venv` using `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` in a POSIX shell, then run:

```bash
python -m pip install -r requirements.txt
python scripts/verify_example.py
```

For GPU execution, install the platform-appropriate PyTorch 2.6.0 build. CPU execution is supported. The verifier strictly loads the released checkpoint and compares the center-slice binary prediction with the saved reference. Expected result: `PASS: strict checkpoint load and center prediction` followed by the reference TIFF SHA-256. An LFS pointer is not a usable weight file; each downloaded checkpoint is approximately 140 MB.

Commands below use POSIX line continuations. In Windows PowerShell, enter each Python command on one line.

## Reproduce the reported fine-tuning

Arrange 384-slice raw and binary-mask TIFF volumes as follows:

```text
RAW_ROOT/MKB2Bin401/*.tif
RAW_ROOT/MKB2Bin402/*.tif
MASK_ROOT/MKB2Bin4All01.view000.tif ... view383.tif
MASK_ROOT/MKB2Bin4All02.view000.tif ... view383.tif
```

From the repository root:

```bash
python scripts/train_and_evaluate.py \
  --raw-root /path/to/RAW_ROOT \
  --mask-root /path/to/MASK_ROOT \
  --checkpoint models/AGUnet_Model00_N2000.pth \
  --out outputs/reproduction \
  --epochs 20 --lr 0.0001
```

Cube 01 supplies training targets; cube 02 supplies validation targets and epoch selection. The complete numerical protocol is in [Model and numerical methods](docs/MODEL_AND_METHODS.md). Full training inputs will be deposited separately; the bundled example is sufficient for inference verification only.

## Inference

For a complete ordered raw TIFF stack:

```bash
python scripts/infer.py \
  --input-dir /path/to/raw_stack \
  --checkpoint models/best_finetuned_agunet_25d.pth \
  --output-dir outputs/predicted
```

Inference predicts at 256 × 256 and, by default, restores masks to the native TIFF dimensions by nearest-neighbor interpolation. Use `--output-grid model` to retain 256 × 256 masks and reproduce the validation grid. The output TIFFs contain values 0 and 1. Edge slices reuse the nearest available slice. No connected-component removal or explicit continuity threshold is applied.

For the bundled center-slice example:

```bash
python scripts/infer.py \
  --input-dir example_data/cube02_slice186/raw \
  --checkpoint models/best_finetuned_agunet_25d.pth \
  --output-dir outputs/example \
  --output-grid model
```

The center slice is `MKB2Bin4Sub02.view186.tif`. Its binary pixel array matches the corresponding reference in `example_data/cube02_slice186/predicted/` in the locally verified environment. TIFF container bytes can differ across writers; numerical behavior can differ across software or hardware. The two outer predictions in this three-slice example use replicated boundary inputs; only the center prediction has its full original context.

## Validation result

The recorded fine-tuning run achieved pooled Dice 0.8893, precision 0.8373, and recall 0.9482 against expert annotations over all 384 cube 02 slices at 256 × 256 and threshold 0.5. Cube 02 was used for epoch selection; these are validation scores, not independent-test performance. The full comparison, metric definitions, and limitations are in [Model and numerical methods](docs/MODEL_AND_METHODS.md); recorded outputs are in `results/`.

## Data provenance and availability

The training images originate from the raw imaging data of the authors' paper, and the reference masks were annotated by an expert in the research team. The submitting researcher trained the original initialization checkpoint and confirms that the final fine-tuned model corresponds to the manuscript results claimed for it. The authors previously confirmed that the original checkpoint was not trained on the two mini-cubes used for this fine-tuning/validation run.

The example contains raw cube 02 slices 185–187 and the expert reference for central slice 186; see its [file guide](example_data/cube02_slice186/README.md). The complete mini-cubes and masks are not bundled. Their persistent deposit/access details will be added when ready. Full fine-tuning and aggregate validation reproduction require those inputs.

## Attribution and citation

The architecture was adapted from Aniket Kolte's [Kaggle Attention Gated U-Net notebook](https://www.kaggle.com/code/aniketkolte04/sennet-hoa-seg-pytorch-attention-gated-unet). See [NOTICE](NOTICE), [LICENSE](LICENSE), and [CITATION.cff](CITATION.cff). The source notebook displays the Apache 2.0 license, confirmed from the screenshot supplied by the authors on 2026-10-29. This repository also contains the Apache-2.0 software license. The exact upstream notebook version remains to be recorded.

## Publication metadata still to confirm

The following records will be completed when available.

- [x] **Upstream code license:** Apache-2.0, confirmed from the source-notebook license screenshot supplied by the authors on 2026-10-29. Attribution is retained in `NOTICE`, and the license text is in `LICENSE`.
- [ ] **Source version and asset terms:** record the exact upstream notebook version and retain any additional upstream notices; document reuse terms for weights, example images, and annotations separately from the notebook code license.
- [ ] **Data deposit — pending:** add the permanent identifier/download or access instructions for both complete raw mini-cubes and expert masks; include specimen/crop identifiers, mini-cube voxel spacing, and a brief annotation protocol. Record the original training split/manifest when available. Do not infer physical sampling from filenames or whole-brain graph settings.
- [ ] **Archive identifier — pending:** add the published release tag, archive DOI/persistent identifier, and release date to `CITATION.cff` and the paper when available. The citation version is 0.1.0. Verify a fresh clone and LFS weight download after publication.
- [ ] **Manuscript consistency:** use the actual three-slice segmentation input/output and probability threshold 0.5; do not claim an explicit continuity filter in this CNN stage. Inpainting and other non-CNN parameters belong to the corresponding parts of the paper.

## Local verification

On 2026-10-29, both checkpoint checksums and strict model loading passed. The center prediction exactly matched the saved binary pixel array on CPU (Dice 0.88788563 against the resized expert mask). The inference CLI passed on both model and native output grids. Verification used Python 3.10.0, PyTorch 2.6.0+cu126, NumPy 2.2.3, OpenCV 4.11.0, and tifffile 2025.2.18. The checkpoint and exact center-prediction verification passed again on 2026-12-07 with the recorded PyTorch 2.6.0 environment. Public download and fresh-install checks remain pending.

The historical comparison figure's “Held-out cube 02” label means excluded from gradient training; cube 02 was used for epoch selection. New plots use “Validation cube 02”.

## Companion Fig. S1 analysis

[Eight-panel vascular segment distributions](analysis/fig_s1/README.md) includes the plotting notebook, compressed per-segment measurements, settings, summary table, and PNG/PDF figure. Marmoset #1 uses a size-normalization factor of 0.5 and Marmoset #2 uses 2.0 for both lengths and diameters. Coordinates and bundled lengths already contain these factors. The notebook applies the diameter factors once during plotting. Binning conversions apply to both measurements: 1.2 µm × 4 = 4.8 µm/unit for both marmosets and 3.0 µm × 8 = 24 µm/unit for both macaques. All graph fragments are included, with 38,669 components for Marmoset #2. Approximate brain-size normalization and provisional graph-unit calibration are documented in the analysis folder.
