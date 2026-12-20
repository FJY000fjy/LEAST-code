# LEAST

Spatial gene expression prediction from frozen UNI features and spatial neighborhoods.

LEAST combines a shared spatial encoder with dataset-specific, low-rank residual
projections. The projection bases are fitted from training-slide morphology and
expression only. A shared gene-indexed output layer handles different gene panels
without treating unobserved genes as zero-valued targets.

## Repository layout

```text
stmodel/       model, subspace fitting, training, inference and metrics
configs/       fixed hyperparameters, genes, folds and sample metadata
scripts/       dataset download, UNI extraction and input validation
baselines/     BLEEP runner, adaptation notes and source references
tests/         protocol and numerical checks
```

## Evaluation protocol

For each slide, the evaluator averages PCC, SCC and MSE across 50 genes.
It then averages slides within each fold, folds within each subset and the
10 subsets with equal weight.

Six joint training rounds cover 29 folds. Each round runs for 100 epochs.
For each fold, training selects the checkpoint with the highest held-out PCC.
The evaluator also supports a shared checkpoint per round. The held-out folds
informed both checkpoint selection and method development, so scores on these
folds do not provide an independent test-set estimate.

## Installation

Python 3.10 and a CUDA-capable GPU are recommended. The reference environment uses
PyTorch 2.6.0 / CUDA 12.4, NumPy 1.26.4, SciPy 1.15.2 and h5py 3.15.1.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[preprocess]'
```

If UNI features already exist, `python -m pip install -e .` is sufficient after
installing PyTorch. Preprocessing dependencies are optional. Commands below are
run from the repository root. Data, pretrained weights and outputs can all live
outside the repository.

## Dataset and features

Use the original 10-subset [HEST benchmark](https://huggingface.co/datasets/MahmoodLab/hest-bench).
The repository contains only the gene panels, split definitions and sample-selection
metadata, not images, expression matrices, embeddings or trained weights.

```bash
export ST_DATA_ROOT=/path/to/hest-bench
export ST_FEATURE_ROOT=/path/to/uni-features

# Inspect the required download size before downloading.
python scripts/download_data.py --output "$ST_DATA_ROOT" --dry-run
python scripts/download_data.py --output "$ST_DATA_ROOT"
```

The script pins dataset revision `b039b5965ed7092f280d4f336da7972ef9a10e1a` and
selects 212 files (approximately 38.86 GiB). It excludes unrelated cohorts and
foundation-model weights. It downloads the released 224×224 RGB patches, so
whole-slide image files are unnecessary for LEAST. Existing files are reused by
the Hugging Face downloader. Storage for the UNI checkpoint, extracted features
and experiment outputs is additional.

Request access to [UNI](https://huggingface.co/MahmoodLab/UNI), accept its terms,
and log in on the machine used for downloading:

```bash
hf auth login
hf download MahmoodLab/UNI pytorch_model.bin --local-dir /path/to/weights/uni

python scripts/extract_uni.py \
  --data-root "$ST_DATA_ROOT" \
  --feature-root "$ST_FEATURE_ROOT" \
  --weights /path/to/weights/uni/pytorch_model.bin \
  --batch-size 128 --device cuda:0

python scripts/check_data.py --config configs/model.json
```

The extractor uses UNI-v1 (`vit_large_patch16_224`, 1024 features), ImageNet
normalization, frozen weights and FP32 outputs. The reference extraction uses
batch size 128, TF32 matrix multiplication disabled and cuDNN TF32 enabled;
training below disables both TF32 settings. Changing extraction batch size,
precision, library version or GPU can change feature values. The release's
128-patch extraction check matches the historical cache exactly on the tested
RTX 4090 environment; this is not an exhaustive re-extraction of all images.

`configs/samples.json` fixes the historical 72 slides and **232,246 spots**.
In particular, IDC/TENX99 uses the first 16,512 patch rows of the released 20,761-row
file, matching all reported experiments. This inherited sample restriction is
preserved explicitly; it is not a new filtering criterion. Barcode and coordinate
checksums prevent silently changing the evaluated rows.

Expected layout:

```text
$ST_DATA_ROOT/
  LUNG/
    adata/TENX118.h5ad
    patches/TENX118.h5
    splits/train_0.csv
    splits/test_0.csv
    var_50genes.json
  ...
$ST_FEATURE_ROOT/
  LUNG/uni_v1_official/fp32/TENX118.h5
  ...
```

Feature HDF5 files contain `embeddings` (N×1024), `coords` (N×2) and `barcodes`.
The loader aligns expression rows by barcode and columns by gene name. Targets
are **log1p of stored raw counts**, with no library-size normalization. Do not
log-transform the downloaded `adata` files in advance. Feature and target
standardization are fitted inside each training run and stored in its checkpoints.

## Training and evaluation

The original experiment and its reproduction used the same default seed in
[configs/model.json](configs/model.json). The commands below train from scratch
and compute metrics from the saved predictions.

```bash
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2

python -m stmodel.train \
  --config configs/model.json --plan configs/splits.json \
  --output /path/to/outputs/least

python -m stmodel.evaluate \
  --run /path/to/outputs/least --plan configs/splits.json
```

Each round pools only its allowed training slides across the 10 subsets. Global
held-out slides and known same-patient aliases are excluded. The number of
training/held-out slides is 49/23, 44/28, 65/7, 66/6, 68/4 and 68/4.
The original subset folds are retained: LUNG/HCC/SKCM/COAD/READ/PRAD have 2 folds,
PAAD has 3, LYMPH_IDC/IDC have 4, and CCRCC has 6.
COAD/TENX111 lacks patient metadata, so complete patient independence cannot be
verified for that slide.

The fixed configuration uses:

- Hidden dimension 256; one-head content attention with query/key dimension 64.
- Up to 24 local neighbors within 3 median spot spacings; randomly aggregate 6
  during training and all 24 at evaluation. The regional branch averages up to
  128 neighbors within 8 spacings. Missing local slots use the central feature.
- A rank-32 expression basis for each subset, obtained by SVD of a ridge response
  fitted on within-slide centered training features and expression (ridge α=1).
- Independent input-channel dropout 0.7 and hidden dropout 0.3.
- Standardized expression MSE + 8 × within-slide PCC loss, with equal-subset
  weighting. Training anchors are tissue spots; evaluation uses all retained rows.
- AdamW, learning rate 0.001, weight decay 1.0, cosine decay, gradient clipping 1.0,
  batch size 1024, evaluation batch size 2048, BF16 encoder and FP32 readout/loss.

There is no scGPT branch, FiLM conditioning, ensemble or later augmentation in this
version. Dataset identity selects the residual projection and observed gene panel.
The historical checkpoint schema contains 689,582 parameters, of which 684,462
participate in the active forward path. The unused 5,120-entry conditioning table
and zero gene-prior buffer are retained solely for checkpoint compatibility.
The 327,680 fixed basis coefficients are buffers, not optimized parameters.
The frozen UNI image encoder is not included in these counts.

Output files include:

```text
least/
  manifest.json
  summary.json
  round0/
    best_LUNG.pt               # best checkpoint for this original fold
    best.pt                    # secondary: one shared selection epoch
    last.pt                    # optimizer, scheduler and RNG state for resume
    result.json
    per_fold/LUNG/TENX141_predictions.npz
    ...
  round1/ ... round5/
  folds_per_fold.csv           # produced by stmodel.evaluate
  subsets_per_fold.csv
```

To resume an interrupted run, repeat its original training command with `--resume`.
Resume checks configuration, source, input-file metadata and fitted statistics;
keep the code and data unchanged during a run. If interruption occurred while
loading inputs, no training state may yet exist. Checkpoints are saved atomically
at epoch boundaries. Do not reuse an old output directory for a new experiment.

### Training with different seeds

Both LEAST and BLEEP read `train.seed` from [configs/model.json](configs/model.json).
Use `--seed 7` to override it for one run. To measure variation across runs,
pass two or more distinct integers in the range 0 to 4294967295 with `--seeds`.
For example, to train and evaluate three new runs, use

```bash
python -m stmodel.train \
  --config configs/model.json --plan configs/splits.json \
  --seeds 7 23 42 --output /path/to/outputs/least_batch

python -m stmodel.evaluate \
  --run /path/to/outputs/least_batch --plan configs/splits.json
```

The runs execute sequentially in `seed_7/`, `seed_23/` and `seed_42/`.
Each directory contains a complete run with its own checkpoints and metrics.
The parent directory records the requested seeds in `seeds.json`. After all
runs finish, `summary.json` reports the mean and sample standard deviation
(`std`, denominator *n* − 1) of PCC, SCC and MSE across seeds, overall and
for each subset. Each seed contributes one score after fold aggregation.
LEAST reports the shared-checkpoint scores separately under `shared_checkpoint`.
Evaluation reads saved predictions and writes the statistics to `metrics_per_fold.json`.
Use `--selection shared` to recompute `metrics_shared.json` instead.
To resume LEAST, repeat the original command with the same seed order and `--resume`.

## Inference

```bash
python -m stmodel.predict \
  --checkpoint /path/to/outputs/least/round0/best_LUNG.pt \
  --feature-root "$ST_FEATURE_ROOT" \
  --dataset LUNG --slide TENX141 \
  --output /path/to/prediction.npz
```

Inference reads only the checkpoint and UNI features/coordinates. It does not
open expression files or refit normalization. Use the checkpoint whose global
round holds out the desired original evaluation fold. Gene order and output
barcodes are stored in the prediction archive.

## Validation and baselines

```bash
python -m unittest discover -s tests -v
```

The tests cover independent metric definitions, incomplete folds, patient overlap,
training-only subspace fitting, seed handling, CPU/CUDA resume and label-free inference.

See [baselines/README.md](baselines/README.md) for BLEEP-UNI training commands,
adaptation notes and links to the other methods' source code. BLEEP-UNI is
the only baseline with a training script in this repository.

## License and acknowledgements

LEAST code is released under the [MIT License](LICENSE).
The BLEEP-derived files retain [Apache-2.0](baselines/LICENSE.BLEEP).
Dataset and pretrained-weight licenses are separate: obtain HEST data and UNI
weights from their official repositories and comply with their access terms.
See [HEST](https://github.com/mahmoodlab/HEST) and
[UNI](https://github.com/mahmoodlab/UNI) for the relevant citations.
