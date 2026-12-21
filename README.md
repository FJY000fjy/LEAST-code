# LEAST

LEAST predicts spatial gene expression from histology images using frozen UNI features, a shared spatial encoder and dataset-specific low-rank projections.

## Repository layout

```text
configs/        Model settings, gene panels, samples and folds
scripts/        Data download, UNI feature extraction and input checks
stmodel/        Model, training, inference and evaluation
baselines/      BLEEP-UNI training and baseline source links
tests/          Protocol and numerical tests
pyproject.toml  Python dependencies
```

## Step 1. Set up the environment

Use an NVIDIA GPU with BF16 support and run all three steps in the same Conda-enabled shell.

```bash
git clone https://github.com/FJY000fjy/LEAST-code.git && cd LEAST-code
conda create -n least python=3.10 -y
conda activate least
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[preprocess]'
```

## Step 2. Prepare the data

Request access to [UNI](https://huggingface.co/MahmoodLab/UNI) on Hugging Face. The [HEST benchmark](https://huggingface.co/datasets/MahmoodLab/hest-bench) download takes about 39 GiB.
If you already have both the dataset and UNI-v1 features, set the two paths and skip to `check_data.py`.

```bash
export ST_DATA_ROOT="$PWD/data/hest-bench"
export ST_FEATURE_ROOT="$PWD/data/uni-features"
hf auth login
python scripts/download_data.py --output "$ST_DATA_ROOT"
hf download MahmoodLab/UNI pytorch_model.bin --local-dir weights/uni
python scripts/extract_uni.py --data-root "$ST_DATA_ROOT" --feature-root "$ST_FEATURE_ROOT" \
  --weights weights/uni/pytorch_model.bin --batch-size 128 --device cuda:0
python scripts/check_data.py --config configs/model.json
```

The data check should confirm **10 subsets, 29 folds, 72 slides and 232,246 spots**.

## Step 3. Train and evaluate

Use a new output directory for each experiment. To resume training, repeat the training command with `--resume`.

```bash
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m stmodel.train --config configs/model.json --plan configs/splits.json --output outputs/least
python -m stmodel.evaluate --run outputs/least --plan configs/splits.json
```

Evaluation prints Pearson correlation (PCC), Spearman correlation (SCC) and mean squared error (MSE).

| File in `outputs/least/` | Contents |
|---|---|
| `summary.json` | Overall and per-subset scores from training |
| `metrics_per_fold.json` | Scores recomputed from saved predictions |
| `folds_per_fold.csv` | One row per fold |
| `subsets_per_fold.csv` | One row per subset |

<details>
<summary>Experimental settings and evaluation protocol</summary>

- [Sample selection](configs/samples.json) includes the first 16,512 spots of IDC/TENX99. Missing patient metadata prevents checking patient overlap for COAD/TENX111.
- LEAST trains for 100 epochs in each of six rounds. We used [seed 1](configs/model.json) for LEAST, its reproduction and BLEEP-UNI. For new experiments, add `--seed 7` or `--seeds 7 23 42` to the training command.
- Each fold uses the checkpoint with the highest validation PCC. The same folds informed method development, so these are validation scores. We average over genes, slides and folds in that order, then weight the 10 subsets equally.

</details>

## Baselines

See [BLEEP-UNI training and source revisions for all ten baselines](baselines/README.md).

## License

LEAST uses the [MIT License](LICENSE). BLEEP-derived code retains the [Apache 2.0 License](baselines/LICENSE.BLEEP).
