"""Joint training with an audited global split, observed-gene losses and exact resume."""

import argparse
from pathlib import Path
import hashlib
import json
import time
import numpy as np
import torch
from torch import nn
from .config import FOLDS
from .experiments import add_seed_arguments, run_seeds
from .data import load_slide, genes_for, load_folds, fit_feature_statistics
from .model import LEAST, CompactContexts, joint_batches, validate_global_round
from .runtime import (
    configure_runtime,
    _autocast,
    drop_input_channels,
    save_checkpoint,
    save_predictions,
    write_json,
    weight_hash,
)
from .metrics import pearson_score, evaluate_slide, mean_metrics, aggregate_folds
from .losses import within_slide_pcc_loss
from .provenance import source_manifest, input_manifest
from .subspace import fit_adapter_subspaces, verify_adapter_state


def fit_joint_statistics(slides, training_keys, panels):
    feature = {}
    target = {}
    for dataset in panels:
        keys = [k for k in training_keys if k.startswith(dataset + "/")]
        if not keys:
            raise ValueError("Every dataset needs training slides")
        names = tuple(k.split("/", 1)[1] for k in keys)
        selected = {k.split("/", 1)[1]: slides[k] for k in keys}
        feature[dataset] = fit_feature_statistics(selected, names)
        ys = np.concatenate([slides[k].targets for k in keys])
        target[dataset] = {
            "mean": ys.mean(0, dtype=np.float64).astype("float32"),
            "std": np.maximum(ys.std(0, dtype=np.float64), 1e-6).astype("float32"),
            "fit_slides": list(names),
        }
    return feature, target


def tensor_statistics(feature, target):
    return {
        kind: {
            d: {
                k: (
                    torch.from_numpy(v.copy())
                    if isinstance(v, np.ndarray)
                    else list(v) if isinstance(v, tuple) else v
                )
                for k, v in stats.items()
            }
            for d, stats in values.items()
        }
        for kind, values in [("feature", feature), ("target", target)]
    }


def equal_statistics(a, b):
    if set(a) != set(b):
        raise ValueError("Joint normalization fields changed")
    for kind in b:
        if set(a[kind]) != set(b[kind]):
            raise ValueError("Joint normalization datasets changed")
        for d in b[kind]:
            if set(a[kind][d]) != set(b[kind][d]):
                raise ValueError("Joint normalization keys changed")
            for key, value in b[kind][d].items():
                other = a[kind][d][key]
                if not (
                    torch.equal(other.cpu(), value) if torch.is_tensor(value) else other == value
                ):
                    raise ValueError("Joint normalization changed: " + d + "/" + key)


@torch.inference_mode()
def predict_joint(model, compact, dataset, target_stats, batch_size, precision):
    model.eval()
    device = compact.features.device
    mean = torch.as_tensor(target_stats["mean"], device=device)
    std = torch.as_tensor(target_stats["std"], device=device)
    values = []
    for start in range(0, len(compact.features), batch_size):
        rows = torch.arange(start, min(start + batch_size, len(compact.features)), device=device)
        with _autocast(device, precision):
            prediction = model(compact.gather(rows), dataset)
        values.append((prediction.float() * std + mean).cpu().numpy())
    return np.concatenate(values)


def selection_score(per_slide, plan):
    """One checkpoint per global round, equal active datasets, then slides."""
    by_dataset = {
        f["dataset"]: float(np.mean([per_slide[f["dataset"] + "/" + s] for s in f["validation"]]))
        for f in plan["active_folds"]
    }
    return float(np.mean(list(by_dataset.values()))), by_dataset


def train_joint_round(
    config,
    plan,
    slides,
    panels,
    output,
    conditioned,
    *,
    aliases=None,
    resume=False,
    stop_after_epoch=None,
    adapter="dataset",
    basis_kind="expression",
    adapter_rank=32,
):
    validate_global_round(plan, slides, aliases)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "last.pt").exists() and not resume:
        raise FileExistsError("Explicit resume required")
    device = configure_runtime(config.train)
    start = time.monotonic()
    feature, target = fit_joint_statistics(slides, plan["train"], panels)
    stats = tensor_statistics(feature, target)
    adapter_state = (
        fit_adapter_subspaces(
            slides, plan["train"], panels, feature, target, adapter_rank, basis_kind
        )
        if adapter != "none"
        else None
    )
    keys = plan["train"] + plan["validation"]
    compact = {
        k: CompactContexts.from_slide(slides[k], config.model, feature[k.split("/")[0]], device)
        for k in keys
    }
    ys = {
        k: torch.from_numpy(
            (slides[k].targets - target[k.split("/")[0]]["mean"]) / target[k.split("/")[0]]["std"]
        ).to(device)
        for k in plan["train"]
    }
    sampling = {k: (k.split("/")[0], slides[k].in_tissue) for k in plan["train"]}
    model = LEAST(
        config.model,
        panels,
        conditioned,
        adapter,
        adapter_rank,
        adapter_state["basis"] if adapter_state is not None else None,
    ).to(device)
    initial_hash = weight_hash(model)
    parameter_digest = hashlib.sha256()
    for name, value in model.named_parameters():
        parameter_digest.update(name.encode())
        parameter_digest.update(value.detach().cpu().numpy().tobytes())
    initial_parameter_hash = parameter_digest.hexdigest()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.train.learning_rate, weight_decay=config.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.train.epochs)
    order_rng = torch.Generator(device="cpu").manual_seed(config.train.seed)
    augment_rng = torch.Generator(device=device).manual_seed(config.train.seed)
    signature = {
        "config": config.to_dict(),
        "plan": plan,
        "panels": {d: list(g) for d, g in panels.items()},
        "conditioned": conditioned,
        "adapter": adapter,
        "basis_kind": basis_kind,
        "adapter_rank": adapter_rank,
        "selection_protocol": "both; per-fold primary",
    }
    history = []
    best = -float("inf")
    best_epoch = 0
    first = 1
    prior_seconds = 0.0
    best_by_dataset = {
        f["dataset"]: {"pcc": -float("inf"), "epoch": 0} for f in plan["active_folds"]
    }
    if resume and (output / "last.pt").exists():
        saved = torch.load(output / "last.pt", map_location=device, weights_only=True)
        if saved["signature"] != signature or saved["initial_hash"] != initial_hash:
            raise ValueError("Joint resume signature changed")
        equal_statistics(saved["statistics"], stats)
        verify_adapter_state(saved["adapter_state"], adapter_state)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        order_rng.set_state(saved["order_rng"].cpu())
        augment_rng.set_state(saved["augmentation_rng"].cpu())
        model.neighbor_generator.set_state(saved["neighbor_rng"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
        history = saved["history"]
        best = saved["best_pcc"]
        best_epoch = saved["best_epoch"]
        first = saved["epoch"] + 1
        prior_seconds = saved["seconds"]
        best_by_dataset = saved["best_by_dataset"]
        for d, record in best_by_dataset.items():
            checkpoint = torch.load(output / f"best_{d}.pt", map_location="cpu", weights_only=True)
            if (
                checkpoint["epoch"] != record["epoch"]
                or checkpoint["validation_pcc"] != record["pcc"]
            ):
                raise ValueError("Per-fold best checkpoint changed during resume")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(first, config.train.epochs + 1):
        model.train()
        batches = joint_batches(sampling, config.train.batch_size, order_rng)
        total = 0.0
        for key, dataset, cpu_rows, weight in batches:
            rows = cpu_rows.to(device)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, config.train.precision):
                x = drop_input_channels(
                    compact[key].gather(rows),
                    config.train.input_dropout,
                    augment_rng,
                    config.train.input_dropout_scope,
                )
                prediction = model(x, dataset)
                y = ys[key][rows]
                mse = (prediction.float() - y).square().mean()
                pcc = within_slide_pcc_loss(
                    prediction, y, torch.zeros(len(rows), dtype=torch.long, device=device), 1
                )
                # Summed epoch weights equal1 per dataset. Multiplying by total
                # batches makes the average stochastic loss the dataset mean.
                loss = (mse + config.train.pcc_weight * pcc) * (weight * len(batches) / len(panels))
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite joint loss")
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.parameters(), config.train.clip_norm, error_if_nonfinite=True
            )
            optimizer.step()
            total += float(loss.detach()) / len(batches)
        scheduler.step()
        per_slide = {
            k: pearson_score(
                predict_joint(
                    model,
                    compact[k],
                    k.split("/")[0],
                    target[k.split("/")[0]],
                    config.train.eval_batch_size,
                    config.train.precision,
                ),
                slides[k].targets,
            )
            for k in plan["validation"]
        }
        score, by_dataset = selection_score(per_slide, plan)
        history.append(
            {
                "epoch": epoch,
                "train_loss": total,
                "validation_pcc": score,
                "validation_datasets": by_dataset,
                "optimizer_steps": len(batches),
            }
        )
        if score > best:
            best = score
            best_epoch = epoch
            save_checkpoint(
                output / "best.pt",
                {
                    "model": model.state_dict(),
                    "signature": signature,
                    "statistics": stats,
                    "adapter_state": adapter_state,
                    "initial_hash": initial_hash,
                    "epoch": epoch,
                    "validation_pcc": score,
                },
            )
        for d, value in by_dataset.items():
            if value > best_by_dataset[d]["pcc"]:
                best_by_dataset[d] = {"pcc": value, "epoch": epoch}
                save_checkpoint(
                    output / f"best_{d}.pt",
                    {
                        "model": model.state_dict(),
                        "signature": signature,
                        "statistics": stats,
                        "adapter_state": adapter_state,
                        "initial_hash": initial_hash,
                        "epoch": epoch,
                        "validation_pcc": value,
                        "selection_dataset": d,
                    },
                )
        save_checkpoint(
            output / "last.pt",
            {
                "model": model.state_dict(),
                "signature": signature,
                "statistics": stats,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "initial_hash": initial_hash,
                "epoch": epoch,
                "history": history,
                "best_pcc": best,
                "best_epoch": best_epoch,
                "adapter_state": adapter_state,
                "best_by_dataset": best_by_dataset,
                "initial_parameter_hash": initial_parameter_hash,
                "order_rng": order_rng.get_state(),
                "augmentation_rng": augment_rng.get_state(),
                "neighbor_rng": model.neighbor_generator.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                "seconds": prior_seconds + time.monotonic() - start,
            },
        )
        if (
            stop_after_epoch is not None
            and epoch >= stop_after_epoch
            and epoch < config.train.epochs
        ):
            return {"status": "interrupted_for_resume_check"}
    model.load_state_dict(
        torch.load(output / "best.pt", map_location=device, weights_only=True)["model"]
    )
    fold_records = []
    per_slide = {}
    for f in plan["active_folds"]:
        d = f["dataset"]
        scores = []
        for name in f["validation"]:
            key = d + "/" + name
            slide = slides[key]
            prediction = predict_joint(
                model,
                compact[key],
                d,
                target[d],
                config.train.eval_batch_size,
                config.train.precision,
            )
            scores.append(evaluate_slide(prediction, slide.targets))
            per_slide[key] = scores[-1]
            dest = output / d
            dest.mkdir(exist_ok=True)
            save_predictions(
                dest / f"{name}_predictions.npz",
                prediction=prediction,
                target=slide.targets,
                genes=np.asarray(panels[d]),
                barcodes=slide.barcodes,
                coordinates=slide.coordinates,
            )
        fold_records.append(
            {
                "dataset": d,
                "fold": f["index"],
                "metrics": mean_metrics(scores),
                "global_round": plan["round"],
                "best_epoch": best_epoch,
            }
        )
    reproduced, _ = selection_score({k: v["pcc"] for k, v in per_slide.items()}, plan)
    if abs(reproduced - best) > 1e-9:
        raise AssertionError("Shared checkpoint does not reproduce selection score")
    individual_folds = []
    individual_slides = {}
    for f in plan["active_folds"]:
        d = f["dataset"]
        saved = torch.load(output / f"best_{d}.pt", map_location=device, weights_only=True)
        model.load_state_dict(saved["model"])
        scores = []
        for name in f["validation"]:
            key = d + "/" + name
            slide = slides[key]
            prediction = predict_joint(
                model,
                compact[key],
                d,
                target[d],
                config.train.eval_batch_size,
                config.train.precision,
            )
            scores.append(evaluate_slide(prediction, slide.targets))
            individual_slides[key] = scores[-1]
            dest = output / "per_fold" / d
            dest.mkdir(parents=True, exist_ok=True)
            save_predictions(
                dest / f"{name}_predictions.npz",
                prediction=prediction,
                target=slide.targets,
                genes=np.asarray(panels[d]),
                barcodes=slide.barcodes,
                coordinates=slide.coordinates,
            )
        metrics = mean_metrics(scores)
        if abs(metrics["pcc"] - best_by_dataset[d]["pcc"]) > 1e-9:
            raise AssertionError("Per-fold checkpoint selection mismatch")
        individual_folds.append(
            {
                "dataset": d,
                "fold": f["index"],
                "metrics": metrics,
                "global_round": plan["round"],
                "best_epoch": saved["epoch"],
            }
        )
    result = {
        "status": "complete",
        "signature": signature,
        "initial_hash": initial_hash,
        "best_epoch": best_epoch,
        "best_selection_pcc": best,
        "history": history,
        "folds": fold_records,
        "per_slide": per_slide,
        "initial_parameter_hash": initial_parameter_hash,
        "best_by_dataset": best_by_dataset,
        "per_fold_selection": {"folds": individual_folds, "per_slide": individual_slides},
        "adapter_details": adapter_state["details"] if adapter_state is not None else None,
        "parameters": sum(p.numel() for p in model.parameters()),
        "compact_bytes": sum(c.bytes for c in compact.values()),
        "gpu_peak_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
        "seconds": prior_seconds + time.monotonic() - start,
    }
    write_json(output / "result.json", result)
    return result


def train_one(args, config, output):
    plan_file = Path(args.plan)
    plan_doc = json.loads(plan_file.read_text())
    if config.train.epochs != 100:
        raise ValueError("The reference experiment requires 100 epochs")
    aliases = {}
    for row in plan_doc["known_patient_groups"]:
        for key in row["slides"]:
            aliases[key] = row["slides"]
    panels = {d: genes_for(config.data, d) for d in FOLDS}
    known_folds = {(d, f.index): f for d in FOLDS for f in load_folds(config.data, d)}
    seen = []
    for plan in plan_doc["rounds"]:
        for f in plan["active_folds"]:
            original = known_folds[(f["dataset"], f["index"])]
            if f["train"] != list(original.train) or f["validation"] != list(original.validation):
                raise ValueError("Original split mismatch")
            seen.append((f["dataset"], f["index"]))
    if set(seen) != set(known_folds) or len(seen) != 29:
        raise ValueError("Incomplete or repeated29fold coverage")
    manifest = {
        "config": config.to_dict(),
        "conditioned": args.conditioned,
        "adapter": args.adapter,
        "basis_kind": args.basis_kind,
        "adapter_rank": args.adapter_rank,
        "plan_sha256": hashlib.sha256(plan_file.read_bytes()).hexdigest(),
        "source": source_manifest(),
        "inputs": input_manifest(config, list(FOLDS)),
        "protocol": "6 global rounds;29 original folds; per-fold best primary and common-checkpoint secondary; both complete prediction audits; dataset-balanced weighted training; full anchors",
    }
    output.mkdir(parents=True, exist_ok=True)
    if (output / "manifest.json").exists():
        if not args.resume or json.loads((output / "manifest.json").read_text()) != manifest:
            raise ValueError("Joint manifest mismatch or missing explicit resume")
    elif any(output.iterdir()):
        raise FileExistsError("Nonempty output directory")
    else:
        write_json(output / "manifest.json", manifest)
    keys = sorted({k for plan in plan_doc["rounds"] for k in plan["train"] + plan["validation"]})
    slides = {k: load_slide(config.data, *k.split("/", 1), panels[k.split("/")[0]]) for k in keys}
    records = []
    individual_records = []
    start = time.monotonic()
    for plan in plan_doc["rounds"]:
        if source_manifest() != manifest["source"]:
            raise ValueError("Source changed during joint training")
        result = train_joint_round(
            config,
            plan,
            slides,
            panels,
            output / f"round{plan['round']}",
            args.conditioned,
            aliases=aliases,
            resume=args.resume,
            adapter=args.adapter,
            basis_kind=args.basis_kind,
            adapter_rank=args.adapter_rank,
        )
        records.extend(result["folds"])
        individual_records.extend(result["per_fold_selection"]["folds"])
    summary = aggregate_folds(individual_records, FOLDS)
    summary.update(
        status="complete",
        seed=config.train.seed,
        scope="full10_joint_study",
        selection="per_fold",
        shared_checkpoint=aggregate_folds(records, FOLDS),
        elapsed_seconds=time.monotonic() - start,
    )
    if source_manifest() != manifest["source"]:
        raise ValueError("Source changed during joint training")
    write_json(output / "summary.json", summary)
    return summary


def run(args):
    return run_seeds(args, train_one)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--plan", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--resume", action="store_true")
    add_seed_arguments(p)
    p.set_defaults(conditioned=False, adapter="dataset", basis_kind="expression")
    p.add_argument("--adapter-rank", type=int, default=32)
    run(p.parse_args())
