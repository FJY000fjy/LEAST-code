"""Validate exact gene panels, folds, feature rows and raw-count targets."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from stmodel.config import Config, FOLDS
from stmodel.data import genes_for, load_folds, load_slide
from stmodel.model import validate_global_round


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/model.json")
    args = p.parse_args()
    cfg = Config.load(args.config)
    root = Path(__file__).resolve().parents[1]
    plan = json.loads((root / "configs/splits.json").read_text())
    samples = json.loads((root / "configs/samples.json").read_text())
    panels = json.loads((root / "configs/genes.json").read_text())
    expected = {(f["dataset"], f["index"]): f for r in plan["rounds"] for f in r["active_folds"]}
    aliases = {k: row["slides"] for row in plan["known_patient_groups"] for k in row["slides"]}
    for r in plan["rounds"]:
        validate_global_round(r, samples, aliases)
    total = 0
    for d in FOLDS:
        if list(genes_for(cfg.data, d)) != panels[d]:
            raise ValueError(f"Gene panel/order changed: {d}")
        for f in load_folds(cfg.data, d):
            old = expected[d, f.index]
            if list(f.train) != old["train"] or list(f.validation) != old["validation"]:
                raise ValueError(f"Split changed: {d}/{f.index}")
        for key, record in samples.items():
            if key.split("/")[0] != d:
                continue
            slide = load_slide(cfg.data, d, key.split("/")[1], panels[d])
            h = hashlib.sha256(("\n".join(slide.barcodes) + "\n").encode()).hexdigest()
            if h != record["barcode_sha256"] or slide.features.shape != (record["spots"], 1024):
                raise ValueError(f"Feature rows changed: {key}")
            if (
                hashlib.sha256(slide.coordinates.astype("float32").tobytes()).hexdigest()
                != record["coordinates_sha256"]
            ):
                raise ValueError(f"Coordinates changed: {key}")
            total += len(slide.features)
    print(
        f"Validated {len(FOLDS)} subsets, {len(expected)} folds, {len(samples)} slides, {total} spots."
    )


if __name__ == "__main__":
    main()
