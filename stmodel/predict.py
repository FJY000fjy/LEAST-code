"""Predict from a saved checkpoint without opening expression files."""

import argparse
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
from .config import Config
from .data import load_slide
from .model import LEAST, CompactContexts
from .runtime import configure_runtime, save_predictions
from .train import predict_joint


def load_predictor(checkpoint, device="cuda:0"):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    sig = saved["signature"]
    config = Config.from_checkpoint(sig["config"])
    config = replace(config, train=replace(config.train, device=device))
    configure_runtime(config.train)
    model = LEAST(
        config.model,
        sig["panels"],
        False,
        "dataset",
        sig["adapter_rank"],
        saved["adapter_state"]["basis"],
    )
    model.load_state_dict(saved["model"], strict=True)
    return model.to(device).eval(), config, saved


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--feature-root", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--slide", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", required=True)
    args = p.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)
    model, config, saved = load_predictor(args.checkpoint, args.device)
    paths = replace(config.data, feature_root=args.feature_root)
    genes = saved["signature"]["panels"][args.dataset]
    slide = load_slide(paths, args.dataset, args.slide, genes, with_targets=False)
    feature = {
        k: v.numpy() if torch.is_tensor(v) else v
        for k, v in saved["statistics"]["feature"][args.dataset].items()
    }
    compact = CompactContexts.from_slide(slide, config.model, feature, args.device)
    pred = predict_joint(
        model,
        compact,
        args.dataset,
        saved["statistics"]["target"][args.dataset],
        config.train.eval_batch_size,
        config.train.precision,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    save_predictions(
        output,
        prediction=pred,
        genes=np.asarray(genes),
        barcodes=slide.barcodes,
        coordinates=slide.coordinates,
    )


if __name__ == "__main__":
    main()
