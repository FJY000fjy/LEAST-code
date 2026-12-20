"""Small manifests used to reject incompatible resumes."""

import hashlib
from pathlib import Path
from .data import load_folds


def source_manifest():
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(__file__).parent.glob("*.py"))
    }


def input_manifest(config, datasets):
    files = set()
    for dataset in datasets:
        data = Path(config.data.expression_root) / dataset
        files.add(data / config.data.genes_file)
        for fold in load_folds(config.data, dataset):
            files.update(data / "splits" / f"{kind}_{fold.index}.csv" for kind in ["train", "test"])
            for slide in fold.train + fold.validation:
                files.add(data / "adata" / f"{slide}.h5ad")
                files.add(
                    Path(config.data.feature_root)
                    / dataset
                    / config.data.feature_encoder
                    / "fp32"
                    / f"{slide}.h5"
                )
    return {
        str(p): {"bytes": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns} for p in sorted(files)
    }
