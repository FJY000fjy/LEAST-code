# Baseline methods

This repository includes a training script for BLEEP-UNI and adaptation notes
for nine other methods. The benchmark uses 10 subsets, 29 folds, 50 genes per
subset and log1p expression targets. Metrics are averaged over genes within
each slide, then over slides within each fold, folds within each subset and
finally the 10 subsets with equal weight.

## Run BLEEP-UNI

Use the [data and UNI features configured for LEAST](../README.md#dataset-and-features).
Run this command from the repository root with a new output directory.

```bash
python -m baselines.train_bleep --config configs/model.json --output /path/to/outputs/bleep
```

The original BLEEP experiment used the default `train.seed` in
[configs/model.json](../configs/model.json). The runner resets the seed at
the start of each fold. It trains for 150 epochs in FP32 with AdamW
(learning rate 0.001, weight decay 0.001) and no early stopping. It uses
batches of 512 and drops any incomplete final batch. For each fold, it
selects the checkpoint with the highest held-out PCC.

- Add `--dataset LUNG` to train and evaluate only that subset.
- Add `--seed 7` to override the configured seed for one run.
- Add `--seeds 7 23 42` to run three separate experiments and compute
  [cross-seed statistics](../README.md#training-with-different-seeds).

BLEEP saves each fold's checkpoint and predictions, plus `folds.json` and
`summary.json` for each run. The runner does not support resuming interrupted runs.

### Implementation

Cached UNI-v1 features replace BLEEP's image encoder. The projection heads
and differentiable soft-target contrastive loss follow the original
implementation, with gradients flowing through the targets. For each fold,
the runner builds a retrieval bank exclusively from training expression
profiles. It averages the 50 nearest profiles by cosine similarity to
predict expression.

[`bleep.py`](bleep.py) derives from the authors' implementation and retains
the [Apache-2.0 license](LICENSE.BLEEP). The benchmark runner
[`train_bleep.py`](train_bleep.py) uses the [MIT license](../LICENSE).

## Other methods

The following notes describe how we adapted the methods for this benchmark.
The upstream repositories linked below document the original methods.
Reproducing the adaptations also requires local data preparation and training
code that this release does not include.

- **STFlow, HiST, MERGE and HEXST** use the same UNI inputs and original gene
  panels. The MERGE adaptation corrects coordinate distances and cluster-node
  indexing. HEXST also uses a frozen scFoundation teacher. We evaluated both
  the official implementation's window and the paper's `R=K` window.
- **FEAST and HINGE** use BF16. FEAST needs image features at additional
  spatial positions. HINGE uses an external expression prior and generative
  inference. It evaluates PCC on the full generated expression every four
  epochs for checkpoint selection.
- **MoLF** uses the authors' pretrained VAE and trains the generator for
  1,000 epochs. The VAE pretraining data may include evaluation expression,
  so training-fold isolation cannot be guaranteed.
- **HistoPrism** uses the paper's learning rate and epoch limit with early
  stopping based on validation MSE. We select the checkpoint with the highest
  PCC per fold along that training trajectory and use this benchmark's
  smaller dataset and gene panels.
- **ST-Path** uses the native GigaPath encoder and authors' weights for
  zero-shot inference. Patient independence from the pretraining data has
  not been verified against a sample-level manifest.

## Source revisions

| Method | Official code | Revision |
|---|---|---|
| STFlow | [STFlow](https://github.com/Graph-and-Geometric-Learning/STFlow) | `880c2eeaa64aaf64ffcd30f3c3278bdab4ab1dbe` |
| BLEEP | [BLEEP](https://github.com/bowang-lab/BLEEP) | `23959670c7407510c1716a173184bdcc18833a35` |
| HiST | [HiST](https://github.com/wwyi1828/HiST) | `562ef39cdfa81cd9f8173700de38a18bceda37bf` |
| MoLF | [MoLF](https://github.com/susuhu/MoLF) | `bf6566a5516a485b753e357c8ef2f9ef74506fc9` |
| MERGE | [MERGE](https://github.com/ags3927/MERGE) | `614f3fceb359c851d539f3415283320c93ceb5e2` |
| FEAST | [FEAST](https://github.com/starforTJ/FEAST) | `c674f9e953d2eded911444cfb545be27c839cfc8` |
| HINGE | [HINGE](https://github.com/donghaifang/HINGE) | `f2fba8012671c3f38369e2df5b9ca297ce08622d` |
| HEXST | [HEXST](https://github.com/QuIIL/HEXST) | `c5c5c004f1fed519ba2fb8e4de01713fc915ccb7` |
| HistoPrism | [HistoPrism](https://github.com/susuhu/HistoPrism) | `8846a67a0016bd4053dcfcd8cc6423e9487c9362` |
| ST-Path | [ST-Path](https://github.com/Graph-and-Geometric-Learning/STPath) | `3b10e6d67ad72e06b2291e2ca2ab801b2c0c511c` |
