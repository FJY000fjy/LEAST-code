"""Protocol, numerical, leakage and checkpoint tests on synthetic data."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from stmodel.config import Config, DataConfig, ModelConfig, TrainConfig
from stmodel.data import Slide
from stmodel.metrics import evaluate_slide, aggregate_folds
from stmodel.model import validate_global_round, CompactContexts
from stmodel.subspace import fit_adapter_subspaces
from stmodel.train import train_joint_round, fit_joint_statistics, predict_joint
from stmodel.predict import load_predictor


def fixture(device="cpu", precision="fp32"):
    rng = np.random.default_rng(1)
    config = Config(
        DataConfig("/unused", "/unused"),
        ModelConfig(
            input_dim=8,
            hidden_dim=12,
            graph_neighbors=4,
            train_neighbor_count=2,
            coarse_neighbors=7,
            attention_dim=4,
        ),
        TrainConfig(epochs=3, batch_size=9, eval_batch_size=11, device=device, precision=precision),
    )
    panels = {"LUNG": ("a", "b", "c"), "HCC": ("c", "d", "e")}
    slides = {}
    for d in panels:
        for name in ["train", "validation"]:
            x = rng.normal(size=(25, 8)).astype("float32")
            y = (x[:, :3] + rng.normal(size=(25, 3)) * 0.1).astype("float32")
            coords = np.array([(i // 5, i % 5) for i in range(25)], dtype="float32")
            slides[d + "/" + name] = Slide(
                name, x, coords, np.array([str(i) for i in range(25)]), y, np.ones(25, bool)
            )
    plan = {
        "round": 0,
        "train": [d + "/train" for d in panels],
        "validation": [d + "/validation" for d in panels],
        "active_folds": [
            dict(dataset=d, index=0, train=["train"], validation=["validation"]) for d in panels
        ],
    }
    return config, plan, slides, panels


class ProtocolTests(unittest.TestCase):
    def test_metrics_against_scipy(self):
        p = np.array([[1, 2, 1], [3, 1, 1], [3, 3, 1], [5, 4, 1]], float)
        y = np.array([[3, 2, 4], [1, 1, 2], [2, 4, 1], [4, 3, 3]], float)
        m = evaluate_slide(p, y)
        self.assertAlmostEqual(
            m["pcc"], sum(pearsonr(p[:, i], y[:, i]).statistic for i in range(2)) / 3
        )
        self.assertAlmostEqual(
            m["scc"], sum(spearmanr(p[:, i], y[:, i]).statistic for i in range(2)) / 3
        )
        self.assertAlmostEqual(m["mse"], np.square(p - y).mean())
        self.assertEqual(m["per_gene"]["pcc"][2], 0.0)

    def test_incomplete_and_duplicate_folds_rejected(self):
        records = [dict(dataset="A", fold=0, metrics=dict(pcc=0.2, scc=0.1, mse=1.0))]
        with self.assertRaises(ValueError):
            aggregate_folds(records, {"A": 2})
        with self.assertRaises(ValueError):
            aggregate_folds(records * 2, {"A": 1})

    def test_patient_overlap_rejected(self):
        _, plan, slides, _ = fixture()
        with self.assertRaises(ValueError):
            validate_global_round(
                plan, slides, {"LUNG/validation": ["LUNG/validation", "LUNG/train"]}
            )

    def test_heldout_expression_does_not_fit_basis(self):
        _, plan, slides, panels = fixture()
        f, t = fit_joint_statistics(slides, plan["train"], panels)
        a = fit_adapter_subspaces(slides, plan["train"], panels, f, t, 2, "expression")
        for k in plan["validation"]:
            slides[k] = replace(slides[k], features=slides[k].features * 1000, targets=None)
        ff, tt = fit_joint_statistics(slides, plan["train"], panels)
        b = fit_adapter_subspaces(slides, plan["train"], panels, ff, tt, 2, "expression")
        self.assertTrue(torch.equal(a["basis"], b["basis"]))

    def check_resume(self, device, precision):
        c, plan, slides, panels = fixture(device, precision)
        with tempfile.TemporaryDirectory() as directory:
            full = Path(directory) / "full"
            resumed = Path(directory) / "resumed"
            a = train_joint_round(c, plan, slides, panels, full, False, adapter_rank=2)
            train_joint_round(
                c, plan, slides, panels, resumed, False, adapter_rank=2, stop_after_epoch=1
            )
            b = train_joint_round(
                c, plan, slides, panels, resumed, False, adapter_rank=2, resume=True
            )
            self.assertEqual(a["history"], b["history"])
            self.assertEqual(a["per_fold_selection"], b["per_fold_selection"])
            sa = torch.load(full / "last.pt", weights_only=True, map_location="cpu")
            sb = torch.load(resumed / "last.pt", weights_only=True, map_location="cpu")
            for key, value in sa["model"].items():
                self.assertTrue(torch.equal(value, sb["model"][key]), key)
            for d in panels:
                saved = torch.load(full / f"best_{d}.pt", weights_only=True, map_location="cpu")
                epoch = max(a["history"], key=lambda row: row["validation_datasets"][d])["epoch"]
                self.assertEqual(saved["epoch"], epoch)
            model, cfg, saved = load_predictor(full / "best_LUNG.pt", device)
            slide = replace(slides["LUNG/validation"], targets=None)
            fs = {
                k: v.numpy() if torch.is_tensor(v) else v
                for k, v in saved["statistics"]["feature"]["LUNG"].items()
            }
            compact = CompactContexts.from_slide(slide, cfg.model, fs, device)
            pred = predict_joint(
                model,
                compact,
                "LUNG",
                saved["statistics"]["target"]["LUNG"],
                cfg.train.eval_batch_size,
                precision,
            )
            with np.load(full / "per_fold/LUNG/validation_predictions.npz") as expected:
                np.testing.assert_array_equal(pred, expected["prediction"])

    def test_cpu_resume_and_label_free_inference(self):
        self.check_resume("cpu", "fp32")

    def test_seed_controls_training_and_resume(self):
        cfg, plan, slides, panels = fixture()
        other = replace(cfg, train=replace(cfg.train, seed=23))
        with tempfile.TemporaryDirectory() as directory:

            def train(config, folder, **options):
                return train_joint_round(
                    config,
                    plan,
                    slides,
                    panels,
                    Path(directory) / folder,
                    False,
                    adapter_rank=2,
                    **options,
                )

            original = train(cfg, "default")
            full = train(other, "full")
            self.assertNotEqual(original["initial_hash"], full["initial_hash"])
            train(other, "partial", stop_after_epoch=1)
            with self.assertRaisesRegex(ValueError, "resume signature"):
                train(cfg, "partial", resume=True)
            resumed = train(other, "partial", resume=True)
            self.assertEqual(full["history"], resumed["history"])
            self.assertEqual(full["per_fold_selection"], resumed["per_fold_selection"])
            model, config, _ = load_predictor(Path(directory) / "full/best_LUNG.pt", "cpu")
            self.assertEqual(config.train.seed, 23)
            self.assertEqual(model.neighbor_generator.initial_seed(), 23)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_resume_and_label_free_inference(self):
        self.check_resume("cuda:0", "bf16")


if __name__ == "__main__":
    unittest.main()
