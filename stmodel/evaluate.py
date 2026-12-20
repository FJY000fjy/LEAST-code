"""Recompute complete fold/subset metrics from saved predictions."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .config import FOLDS
from .metrics import evaluate_slide, mean_metrics, aggregate_folds, aggregate_seeds
from .runtime import write_json


def evaluate(run, plan, selection="per_fold"):
    run = Path(run)
    if (run / "seeds.json").is_file():
        summaries = []
        for seed in json.loads((run / "seeds.json").read_text()):
            if type(seed) is not int:
                raise ValueError("Invalid seed in seeds.json")
            folder = run / f"seed_{seed}"
            manifest = json.loads((folder / "manifest.json").read_text())
            if manifest["config"]["train"]["seed"] != seed:
                raise ValueError(f"Seed mismatch in {folder}")
            summary = evaluate_one(folder, plan, selection)
            summaries.append(dict(summary, seed=seed))
        result = aggregate_seeds(summaries)
        write_json(run / f"metrics_{selection}.json", result)
        return result
    return evaluate_one(run, plan, selection)


def evaluate_one(run, plan, selection):
    records = []
    for r in plan["rounds"]:
        root = run / f"round{r['round']}"
        if selection == "per_fold":
            root = root / "per_fold"
        for f in r["active_folds"]:
            scores = []
            for name in f["validation"]:
                with np.load(
                    root / f["dataset"] / f"{name}_predictions.npz", allow_pickle=False
                ) as data:
                    scores.append(evaluate_slide(data["prediction"], data["target"]))
            records.append(
                {"dataset": f["dataset"], "fold": f["index"], "metrics": mean_metrics(scores)}
            )
    summary = aggregate_folds(records, FOLDS)
    write_json(run / f"metrics_{selection}.json", summary)
    for kind, rows in [
        ("folds", [dict(dataset=r["dataset"], fold=r["fold"], **r["metrics"]) for r in records]),
        ("subsets", [dict(dataset=d, **m) for d, m in summary["datasets"].items()]),
    ]:
        with (run / f"{kind}_{selection}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True)
    p.add_argument("--plan", default="configs/splits.json")
    p.add_argument("--selection", choices=["per_fold", "shared"], default="per_fold")
    args = p.parse_args()
    result = evaluate(args.run, json.loads(Path(args.plan).read_text()), args.selection)
    metrics = {k: result[k] for k in ("mean", "std")} if "std" in result else result["mean"]
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
