"""Run each requested seed in its own directory and summarize complete runs."""

from dataclasses import replace
import json
from pathlib import Path
import sys

from .config import Config
from .metrics import aggregate_seeds
from .runtime import write_json


def add_seed_arguments(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seed", type=int, help="Override train.seed for one run")
    group.add_argument(
        "--seeds", type=int, nargs="+", help="Run two or more distinct seeds sequentially"
    )


def run_seeds(args, train_one):
    config = Config.load(args.config)
    output = Path(args.output)
    seeds = getattr(args, "seeds", None)
    if seeds is None:
        seed = getattr(args, "seed", None)
        if seed is not None:
            config = replace(config, train=replace(config.train, seed=seed))
        summary = train_one(args, config, output)
        print(json.dumps(summary["mean"]), flush=True)
        return summary

    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("--seeds requires at least two distinct seeds without duplicates")
    # Validate the entire request before allocating outputs or starting training.
    configs = [replace(config, train=replace(config.train, seed=s)) for s in seeds]
    seed_file = output / "seeds.json"
    if output.exists() and any(output.iterdir()):
        if not getattr(args, "resume", False) or not seed_file.is_file():
            raise FileExistsError(f"Use a new output directory: {output}")
        if json.loads(seed_file.read_text()) != seeds:
            raise ValueError("Resume requires the original seed list in the same order")
    else:
        write_json(seed_file, seeds)

    summaries = []
    for cfg in configs:
        seed = cfg.train.seed
        print(f"Training seed {seed}", file=sys.stderr, flush=True)
        summary = train_one(args, cfg, output / f"seed_{seed}")
        if summary["seed"] != seed:
            raise ValueError("Training returned a result for the wrong seed")
        summaries.append(summary)
    result = aggregate_seeds(summaries)
    write_json(output / "summary.json", result)
    print(json.dumps({"mean": result["mean"], "std": result["std"]}), flush=True)
    return result
