"""Train BLEEP-UNI under the common 10-subset benchmark protocol."""

import argparse
import numpy as np
import torch
from .bleep import CLIPModel, predict
from stmodel.config import FOLDS
from stmodel.data import genes_for, load_folds, load_slide
from stmodel.experiments import add_seed_arguments, run_seeds
from stmodel.metrics import pearson_score, evaluate_slide, mean_metrics, aggregate_folds
from stmodel.runtime import save_checkpoint, save_predictions, seed_everything, write_json


EPOCHS = 150


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/model.json")
    p.add_argument("--output", required=True)
    p.add_argument(
        "--dataset", choices=list(FOLDS), help="Optional single-subset run, reported as such"
    )
    add_seed_arguments(p)
    run_seeds(p.parse_args(), train_one)


def train_one(args, cfg, out):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(cfg.train.device)
    records = []
    datasets = [args.dataset] if args.dataset else list(FOLDS)
    for d in datasets:
        genes = genes_for(cfg.data, d)
        for fold in load_folds(cfg.data, d):
            seed_everything(cfg.train.seed)
            slides = [load_slide(cfg.data, d, s, genes) for s in fold.train]
            x = torch.from_numpy(np.concatenate([s.features for s in slides])).to(device)
            y = torch.from_numpy(np.concatenate([s.targets for s in slides])).to(device)
            val = {s: load_slide(cfg.data, d, s, genes) for s in fold.validation}
            net = CLIPModel().to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.001)
            folder = out / d / f"fold{fold.index}"
            folder.mkdir(parents=True)
            best = -float("inf")
            for epoch in range(1, EPOCHS + 1):
                net.train()
                order = torch.randperm(len(x), device=device)
                steps = len(x) // 512
                if not steps:
                    raise ValueError("Training set smaller than batch size 512")
                for ids in order[: steps * 512].split(512):
                    loss = net({"image": x[ids], "reduced_expression": y[ids]})
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Nonfinite BLEEP loss")
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                predictions = {
                    s: predict(net, torch.from_numpy(v.features).to(device), y).cpu().numpy()
                    for s, v in val.items()
                }
                score = float(
                    np.mean([pearson_score(predictions[s], v.targets) for s, v in val.items()])
                )
                if score > best:
                    best = score
                    save_checkpoint(
                        folder / "best.pt",
                        {
                            "model": net.state_dict(),
                            "seed": cfg.train.seed,
                            "epoch": epoch,
                            "pcc": best,
                            "train_slides": list(fold.train),
                            "genes": list(genes),
                        },
                    )
            net.load_state_dict(
                torch.load(folder / "best.pt", map_location=device, weights_only=True)["model"]
            )
            scores = []
            for s, v in val.items():
                pred = predict(net, torch.from_numpy(v.features).to(device), y).cpu().numpy()
                scores.append(evaluate_slide(pred, v.targets))
                save_predictions(
                    folder / f"{s}.npz",
                    prediction=pred,
                    target=v.targets,
                    genes=np.asarray(genes),
                    barcodes=v.barcodes,
                )
            records.append({"dataset": d, "fold": fold.index, "metrics": mean_metrics(scores)})
    summary = aggregate_folds(records, {d: FOLDS[d] for d in datasets})
    summary["seed"] = cfg.train.seed
    write_json(out / "folds.json", records)
    write_json(out / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
