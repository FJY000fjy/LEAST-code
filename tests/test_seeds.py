"""Check seed selection, output isolation and aggregation across runs."""

import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from stmodel.config import Config, DataConfig, TrainConfig
from stmodel.evaluate import evaluate
from stmodel.experiments import add_seed_arguments, run_seeds
from stmodel.metrics import aggregate_folds, aggregate_seeds


def scores(seed, value):
    metrics = dict(pcc=value, scc=value / 2, mse=1 - value)
    summary = aggregate_folds([dict(dataset="A", fold=0, metrics=metrics)], {"A": 1})
    return dict(summary, seed=seed, shared_checkpoint=summary)


class SeedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / "out"
        self.config = Path(temp.name) / "config.json"
        config = Config(DataConfig("/unused", "/unused"), train=TrainConfig(seed=19))
        self.config.write_text(json.dumps(config.to_dict()))

    def args(self, *flags):
        parser = argparse.ArgumentParser()
        add_seed_arguments(parser)
        parser.add_argument("--resume", action="store_true")
        parser.set_defaults(output=self.output, config=self.config)
        return parser.parse_args(flags)

    def test_seed_override_and_default_keep_original_layout(self):
        for flags, expected in [((), 19), (("--seed", "0"), 0)]:
            train = Mock(return_value=scores(expected, 0.5))
            with patch("builtins.print"):
                run_seeds(self.args(*flags), train)
            _, cfg, path = train.call_args.args
            self.assertEqual(cfg.train.seed, expected)
            self.assertEqual(path, self.output)
            self.assertEqual(Config.load(self.config).train.seed, 19)

    def test_invalid_seed_list_rejected_before_training(self):
        train = Mock()
        for values in [("7",), ("7", "7"), ("7", "-1"), ("7", str(2**32))]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                run_seeds(self.args("--seeds", *values), train)
        train.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_incomplete_batch_and_resume(self):
        args = self.args("--seeds", "7", "9")
        with patch("builtins.print"):
            train = Mock(side_effect=[scores(7, 0.1), RuntimeError("interrupted")])
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run_seeds(args, train)
            self.assertFalse((self.output / "summary.json").exists())
            with self.assertRaises(FileExistsError):
                run_seeds(args, train)
            with self.assertRaisesRegex(ValueError, "original seed list"):
                run_seeds(self.args("--resume", "--seeds", "7", "8"), train)
            args.resume = True
            train = Mock(side_effect=[scores(7, 0.1), scores(9, 0.5)])
            combined = run_seeds(args, train)
        self.assertEqual(combined, json.loads((self.output / "summary.json").read_text()))
        self.assertAlmostEqual(combined["mean"]["pcc"], 0.3)
        self.assertAlmostEqual(combined["std"]["pcc"], 0.08**0.5)
        self.assertAlmostEqual(combined["datasets"]["A"]["std"]["scc"], 0.02**0.5)
        self.assertEqual(combined["shared_checkpoint"]["mean"], combined["mean"])

    def test_incompatible_runs_rejected(self):
        base = scores(7, 0.2)
        other = scores(9, 0.3)
        for bad in (
            base,
            dict(other, num_folds=2),
            dict(other, status="partial"),
            scores(9, float("nan")),
        ):
            with self.assertRaises(ValueError):
                aggregate_seeds([base, bad])

    @patch("stmodel.evaluate.FOLDS", {"A": 1})
    def test_evaluate_uses_predictions_and_checks_run_seeds(self):
        fold = dict(dataset="A", index=0, validation=["slide"])
        plan = {"rounds": [dict(round=0, active_folds=[fold])]}
        self.output.mkdir()
        (self.output / "seeds.json").write_text("[7, 9]")
        target = np.array([[0], [1], [2]])
        for seed, pred in [(7, target), (9, target[::-1])]:
            folder = self.output / f"seed_{seed}"
            path = folder / "round0/per_fold/A"
            path.mkdir(parents=True)
            manifest = {"config": {"train": {"seed": seed}}}
            (folder / "manifest.json").write_text(json.dumps(manifest))
            np.savez(path / "slide_predictions.npz", target=target, prediction=pred)
        result = evaluate(self.output, plan)
        self.assertEqual(result["mean"]["pcc"], 0)
        self.assertAlmostEqual(result["std"]["pcc"], 2**0.5)
        self.assertEqual(result, json.loads((self.output / "metrics_per_fold.json").read_text()))
        wrong_seed = (self.output / "seed_9/manifest.json").read_text()
        (self.output / "seed_7/manifest.json").write_text(wrong_seed)
        with self.assertRaisesRegex(ValueError, "Seed mismatch"):
            evaluate(self.output, plan)
