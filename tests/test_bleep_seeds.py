"""Exercise the BLEEP CLI and real training loop on two synthetic folds."""

from functools import partial
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

import numpy as np
import torch

from baselines import train_bleep
from baselines.bleep import CLIPModel
from stmodel.config import Config, DataConfig, TrainConfig
from stmodel.data import Fold, Slide


class BleepSeedTests(unittest.TestCase):
    def test_each_fold_uses_requested_seed_and_records_it(self):
        rng = np.random.default_rng(17)
        folds = [Fold("LUNG", i, (f"train{i}",), (f"test{i}",)) for i in range(2)]

        slides = {}
        for name in ("train0", "test0", "train1", "test1"):
            n = 512 if name.startswith("train") else 8
            x = rng.standard_normal((n, 4), dtype=np.float32)
            slides[name] = Slide(
                name, x, np.zeros((n, 2)), np.arange(n).astype(str), x[:, :2], np.ones(n, bool)
            )

        def load_slide(data, dataset, name, genes):
            return slides[name]

        cfg = Config(DataConfig("/unused", "/unused"), train=TrainConfig(device="cpu"))
        with tempfile.TemporaryDirectory() as directory:
            config = Path(directory) / "config.json"
            config.write_text(json.dumps(cfg.to_dict()))
            out = Path(directory) / "runs"
            argv = ["train_bleep", "--dataset", "LUNG", "--config", str(config)]
            argv += ["--output", str(out), "--seeds", "7", "23"]
            model = partial(CLIPModel, image_embedding=4, spot_embedding=2)
            with (
                patch("sys.argv", argv),
                patch("sys.stdout", new_callable=StringIO),
                patch("sys.stderr", new_callable=StringIO),
                patch.object(train_bleep, "EPOCHS", 1),
                patch.object(train_bleep, "genes_for", return_value=("a", "b")),
                patch.object(train_bleep, "load_folds", return_value=folds),
                patch.object(train_bleep, "load_slide", load_slide),
                patch.object(train_bleep, "CLIPModel", model),
                patch.object(
                    train_bleep, "seed_everything", wraps=train_bleep.seed_everything
                ) as reset,
            ):
                train_bleep.main()

            self.assertEqual(reset.call_args_list, [call(7), call(7), call(23), call(23)])
            combined = json.loads((out / "summary.json").read_text())
            self.assertEqual(combined["seeds"], [7, 23])
            self.assertEqual(set(combined["datasets"]), {"LUNG"})
            pcc = []
            for seed in (7, 23):
                run = out / f"seed_{seed}"
                summary = json.loads((run / "summary.json").read_text())
                self.assertEqual(summary["seed"], seed)
                self.assertEqual(summary["num_folds"], 2)
                pcc.append(summary["mean"]["pcc"])
                self.assertEqual(len(json.loads((run / "folds.json").read_text())), 2)
                for fold in folds:
                    path = run / "LUNG" / f"fold{fold.index}" / "best.pt"
                    self.assertEqual(torch.load(path, weights_only=True)["seed"], seed)
            self.assertAlmostEqual(combined["mean"]["pcc"], np.mean(pcc))
            self.assertAlmostEqual(combined["std"]["pcc"], np.std(pcc, ddof=1))
