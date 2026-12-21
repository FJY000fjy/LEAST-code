# Baselines

This repository includes a training script for BLEEP-UNI and [source links](#baseline-sources) for all ten methods.

## Run BLEEP-UNI

Follow LEAST's [environment setup](../README.md#step-1-set-up-the-environment) and [data preparation](../README.md#step-2-prepare-the-data) steps. Run this command from the repository root with a fresh output directory.

```bash
python -m baselines.train_bleep --config configs/model.json --output outputs/bleep
```

BLEEP-UNI uses the same UNI features and 29 folds as LEAST. The benchmark uses 50 genes per subset and `log1p` expression targets. Scores are averaged over genes, slides, folds and finally the 10 subsets with equal weight.

### Training settings

| Parameter | Value |
|---|---|
| Epochs | 150 |
| Batch size | 512 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.001 |
| Precision | FP32 |
| Early stopping | Disabled |
| Drop incomplete final batch | Yes |
| Checkpoint selection | Highest validation PCC per fold |

### Optional arguments

- `--dataset LUNG` trains and evaluates only the LUNG subset.
- `--seed 7` overrides the configured seed for one run.
- `--seeds 7 23 42` runs three experiments and reports the mean and sample standard deviation across seeds.

## Baseline sources

| Method | Official code | Commit |
|---|---|---|
| STFlow | [GitHub](https://github.com/Graph-and-Geometric-Learning/STFlow) | [`880c2ee`](https://github.com/Graph-and-Geometric-Learning/STFlow/commit/880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe) |
| BLEEP | [GitHub](https://github.com/bowang-lab/BLEEP) | [`2395967`](https://github.com/bowang-lab/BLEEP/commit/23959670c7407510c1716a173184bdcc18833a35) |
| HiST | [GitHub](https://github.com/wwyi1828/HiST) | [`562ef39`](https://github.com/wwyi1828/HiST/commit/562ef39cdfa81cd9f8173700de38a18bceda37bf) |
| MoLF | [GitHub](https://github.com/susuhu/MoLF) | [`bf6566a`](https://github.com/susuhu/MoLF/commit/bf6566a5516a485b753e357c8ef2f9ef74506fc9) |
| MERGE | [GitHub](https://github.com/ags3927/MERGE) | [`614f3fc`](https://github.com/ags3927/MERGE/commit/614f3fceb359c851d539f3415283320c93ceb5e2) |
| FEAST | [GitHub](https://github.com/starforTJ/FEAST) | [`c674f9e`](https://github.com/starforTJ/FEAST/commit/c674f9e953d2eded911444cfb545be27c839cfc8) |
| HINGE | [GitHub](https://github.com/donghaifang/HINGE) | [`f2fba80`](https://github.com/donghaifang/HINGE/commit/f2fba8012671c3f38369e2df5b9ca297ce08622d) |
| HEXST | [GitHub](https://github.com/QuIIL/HEXST) | [`c5c5c00`](https://github.com/QuIIL/HEXST/commit/c5c5c004f1fed519ba2fb8e4de01713fc915ccb7) |
| HistoPrism | [GitHub](https://github.com/susuhu/HistoPrism) | [`8846a67`](https://github.com/susuhu/HistoPrism/commit/8846a67a0016bd4053dcfcd8cc6423e9487c9362) |
| ST-Path | [GitHub](https://github.com/Graph-and-Geometric-Learning/STPath) | [`3b10e6d`](https://github.com/Graph-and-Geometric-Learning/STPath/commit/3b10e6d67ad72e06b2291e2ca2ab801b2c0c511c) |
