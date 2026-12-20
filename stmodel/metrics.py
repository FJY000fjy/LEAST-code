"""Gene → slide → fold → dataset averaging, with constant correlations set to zero."""

from collections import defaultdict
import numpy as np
from scipy.stats import rankdata


def _arrays(prediction, target):
    p = np.asarray(prediction, dtype=np.float64)
    y = np.asarray(target, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 2 or min(p.shape) == 0 or p.shape[0] < 2:
        raise ValueError(f"Expected matching [spots>=2, genes>=1] arrays, got {p.shape}, {y.shape}")
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite predictions or labels; refusing to report a misleading score")
    return p, y


def _correlation(p, y):
    p = p - p.mean(axis=0)
    y = y - y.mean(axis=0)
    denominator = np.sqrt(np.sum(p * p, axis=0) * np.sum(y * y, axis=0))
    result = np.divide(
        np.sum(p * y, axis=0),
        denominator,
        out=np.zeros(p.shape[1], dtype=np.float64),
        where=denominator > 0,
    )
    return np.clip(result, -1.0, 1.0)


def pearson_score(prediction, target):
    return float(_correlation(*_arrays(prediction, target)).mean())


def evaluate_slide(prediction, target):
    p, y = _arrays(prediction, target)
    pcc = _correlation(p, y)
    scc = _correlation(rankdata(p, method="average", axis=0), rankdata(y, method="average", axis=0))
    mse = np.square(p - y).mean(axis=0)
    return {
        "pcc": float(pcc.mean()),
        "scc": float(scc.mean()),
        "mse": float(mse.mean()),
        "per_gene": {"pcc": pcc.tolist(), "scc": scc.tolist(), "mse": mse.tolist()},
        "spots": int(len(y)),
        "genes": int(y.shape[1]),
    }


def mean_metrics(records):
    if not records:
        raise ValueError("Cannot average an empty set")
    return {
        key: float(np.mean([record[key] for record in records])) for key in ("pcc", "scc", "mse")
    }


def aggregate_folds(records, expected_folds):
    """Reject incomplete/duplicate coverage; never report partial folds as full results."""
    groups = defaultdict(dict)
    for record in records:
        dataset, fold = record["dataset"], record["fold"]
        if dataset not in expected_folds or fold in groups[dataset]:
            raise ValueError(f"Unexpected dataset or duplicate fold: {dataset}/{fold}")
        groups[dataset][fold] = record["metrics"]
    if set(groups) != set(expected_folds):
        raise ValueError("Dataset coverage is incomplete")
    result = {}
    for dataset, count in expected_folds.items():
        if set(groups[dataset]) != set(range(count)):
            raise ValueError(f"Incomplete folds for {dataset}")
        result[dataset] = mean_metrics(list(groups[dataset].values()))
    return {
        "mean": mean_metrics(list(result.values())),
        "datasets": result,
        "num_folds": len(records),
        "num_datasets": len(result),
    }


def _seed_statistics(rows):
    values = np.array([[r[k] for k in ("pcc", "scc", "mse")] for r in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite metric in seed results")
    return {
        "mean": mean_metrics(rows),
        "std": dict(zip(("pcc", "scc", "mse"), values.std(axis=0, ddof=1).tolist())),
    }


def aggregate_seeds(summaries):
    """Average complete per-seed scores with equal weight and sample standard deviation."""
    seeds = [s["seed"] for s in summaries]
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("Expected at least two distinct seeds without duplicates")
    first = summaries[0]
    for s in summaries:
        if (
            s.get("status", "complete") != "complete"
            or s["num_folds"] != first["num_folds"]
            or s["datasets"].keys() != first["datasets"].keys()
            or s["num_datasets"] != len(s["datasets"])
            or ("shared_checkpoint" in s) != ("shared_checkpoint" in first)
        ):
            raise ValueError("Incomplete or incompatible seed results")
    result = {
        "seeds": seeds,
        "num_seeds": len(seeds),
        "num_folds": first["num_folds"],
        "num_datasets": first["num_datasets"],
        **_seed_statistics([s["mean"] for s in summaries]),
        "datasets": {
            d: _seed_statistics([s["datasets"][d] for s in summaries]) for d in first["datasets"]
        },
    }
    if "shared_checkpoint" in first:
        result["shared_checkpoint"] = aggregate_seeds(
            [dict(s["shared_checkpoint"], seed=s["seed"]) for s in summaries]
        )
    return result
