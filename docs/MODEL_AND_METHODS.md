# Model and numerical methods

## Purpose and scope

The released model predicts the vascular segmentation of a central reconstructed slice from that slice and its two immediate neighbors. “2.5D” describes the three-slice input to a network using 2D convolutions. The output is a binary vessel mask, not a reconstructed grayscale denoised image. Neighbor context is not an explicit vascular-continuity test. No continuity threshold, component removal, inpainting, reconnection, or maximum-gap operation is applied by these scripts.

## Architecture

The executable definition is `AttentionUNet` in `scripts/train_and_evaluate.py`, adapted from the upstream notebook credited in `NOTICE`.

| Setting | Released implementation |
| --- | --- |
| Input channels | 3, ordered as previous, central, next slice |
| Input grid | 256 × 256 pixels |
| Encoder widths | 64, 128, 256, 512, 1024 channels |
| Convolution blocks | Two 3 × 3 convolutions, padding 1, each followed by batch normalization and ReLU |
| Downsampling | Four 2 × 2 max-pooling operations |
| Upsampling | Nearest-neighbor factor 2, then 3 × 3 convolution, batch normalization, ReLU |
| Skip connections | Four attention gates, followed by concatenation and convolution blocks |
| Attention intermediate widths | 256, 128, 64, 32, from deepest to shallowest |
| Gate computation | Separate 1 × 1 projections with batch normalization, sum, ReLU, 1 × 1 projection, batch normalization, sigmoid; multiply skip features |
| Output | 1 × 1 convolution to one logit channel; sigmoid gives vessel probability |
| Trainable parameters | 34,878,573 |

## Input and output handling

Slices are read from lexicographically sorted `.tif` filenames; use zero-padded indices. Slice offsets are [-1, 0, +1]. At a volume boundary, the nearest available slice is replicated. Convert the triplet to float32 and divide by the maximum intensity across all three planes when that maximum is positive. Resize each plane to 256 × 256 using OpenCV area interpolation. Reference masks must be 2D with values 0 and 1 and are resized with nearest-neighbor interpolation.

Threshold sigmoid probability at **p ≥ 0.5**. Output masks are uint8 with values 0 and 1. `infer.py` defaults to resizing the binary prediction to the native input dimensions by nearest-neighbor interpolation, after thresholding. `--output-grid model` preserves the 256 × 256 prediction grid used for validation. Restoring native dimensions does not restore resolution lost in resizing. There is no additional morphological or connectivity postprocessing.

## Checkpoints and initialization

| File | Role |
| --- | --- |
| `models/AGUnet_Model00_N2000.pth` | Earlier 2D checkpoint trained by the submitting researcher; initialization for this fine-tuning run |
| `models/best_finetuned_agunet_25d.pth` | Fine-tuned 2.5D model; selected epoch 20 from the recorded 20-epoch run |

The earlier three-channel model used replicated central-slice input. Fine-tuning changes the input content to neighboring slices without changing tensor shapes. All parameters are trainable, and the initialization loads with strict state-dictionary matching. The original file contains a state dictionary; the fine-tuned file contains `model_state_dict`, `epoch`, and `validation_dice`.

SHA-256 identities are recorded in `CHECKSUMS.sha256` and `results/run_summary.json`. The researcher confirms having trained the original checkpoint and confirms the final model-to-manuscript correspondence. The original training images came from the raw data of the authors' paper, with masks annotated by an expert in the research team. The authors confirm that the original checkpoint was not trained on the two mini-cubes used here. A detailed original-training split/manifest and history are not included; the provided initialization weights are sufficient to execute the released fine-tuning workflow. No claim of an independent test is made for the initialization or final checkpoint.

## Recorded fine-tuning protocol

| Parameter | Value |
| --- | --- |
| Training volume | MKB2Bin401; central indices 0, 2, …, 382 (192 samples) |
| Model-selection volume | MKB2Bin402; central indices 0, 4, …, 380 (96 samples) |
| Final validation | All 384 central slices of MKB2Bin402 |
| Epochs | 20 |
| Batch size | 2 |
| Optimizer | AdamW, learning rate 0.0001 |
| AdamW defaults in PyTorch 2.6 | betas (0.9, 0.999), epsilon 1e-8, weight decay 0.01, amsgrad false |
| Loss | Mean BCEWithLogits + mean per-sample soft Dice loss, equal weights |
| Soft Dice | 1 − (2 sum(p·y) + 1)/(sum(p) + sum(y) + 1), averaged across samples |
| Augmentation | Independent horizontal/vertical flips, each probability 0.5; uniformly sampled rotations 0°, 90°, 180°, 270°; applied identically to triplet and mask |
| Seed | Python, NumPy, PyTorch: 42 |
| Data loader | Training shuffled; validation unshuffled; num_workers=0 |
| Selection | Highest pooled validation Dice on the 96 model-selection slices; strict improvement replaces the checkpoint |
| CUDA training | Automatic mixed precision with gradient scaling |
| Learning-rate scheduler | None |
| Early stopping | None |

Use the complete command in `README.md` with `--epochs 20 --lr 0.0001`; these explicit values override the script's exploratory defaults of 5 epochs and 0.00001. `results/history.csv` contains the recorded epoch losses and selection scores.

The recorded environment is Python 3.10, PyTorch 2.6.0 with CUDA 12.6, and an NVIDIA GeForce RTX 4060 Laptop GPU. Package versions are recorded in `requirements.txt`. The script enables cuDNN benchmarking; a fixed seed does not guarantee bitwise-identical retraining across hardware/software. The supplied weights and reference prediction identify the recorded result.

## Validation and limitations

Counts are pooled across pixels of all evaluated slices at 256 × 256. Dice is 2TP/(P+T), precision TP/P, recall TP/T, and IoU TP/(P+T−TP), where P and T are predicted and annotated foreground counts. They are not averages of per-slice Dice scores. Empty-set conventions are defined in `metrics()`.

| Full cube 02 result | Initialization | Fine-tuned |
| --- | --- | --- |
| Dice | 0.0429 | 0.8893 |
| Precision | 0.0219 | 0.8373 |
| Recall | 1.0000 | 0.9482 |
| IoU | 0.0219 | 0.8007 |

Both checkpoints are evaluated with the same neighboring-slice input pipeline. The initialization result is therefore a baseline under this pipeline, not a reproduction of its original 2D training evaluation.

Masks were annotated by an expert in the research team, as confirmed by the authors. Cube 02 was excluded from gradient training but used for epoch selection; it is validation data, not an independent test set. The cubes appear to originate from one specimen; independent-specimen generalization and inter-annotator agreement have not been established. The original checkpoint provenance above reflects author confirmation; a sample-level training manifest has not been deposited.

Comparison slices 186, 89, 93, 2, and 362 were selected by foreground-mask-area quantiles, not prediction performance. The bundled center-slice Dice is approximately 0.8879. These scores describe agreement with the expert annotations under the stated preprocessing.
