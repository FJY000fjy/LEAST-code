from dataclasses import dataclass
from pathlib import Path
import csv
import json
import h5py
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree
from .config import DataConfig, FOLDS


@dataclass(frozen=True)
class Fold:
    dataset: str
    index: int
    train: tuple[str, ...]
    validation: tuple[str, ...]


@dataclass
class Slide:
    name: str
    features: np.ndarray
    coordinates: np.ndarray
    barcodes: np.ndarray
    targets: np.ndarray | None
    in_tissue: np.ndarray


def _strings(array):
    return np.asarray(array).reshape(-1).astype(str)


def genes_for(paths: DataConfig, dataset: str):
    names = json.loads((Path(paths.expression_root) / dataset / paths.genes_file).read_text())[
        "genes"
    ]
    if not names or len(names) != len(set(names)):
        raise ValueError("Gene names must be unique and nonempty")
    return tuple(names)


def load_folds(paths: DataConfig, dataset: str):
    if dataset not in FOLDS:
        raise ValueError(f"Unknown dataset: {dataset}")
    directory = Path(paths.expression_root) / dataset / "splits"

    def ids(path):
        with path.open(newline="") as handle:
            values = tuple(row["sample_id"] for row in csv.DictReader(handle))
        if not values or len(values) != len(set(values)):
            raise ValueError(f"Empty or duplicate slide IDs: {path}")
        return values

    train_files = {int(p.stem.split("_")[-1]) for p in directory.glob("train_*.csv")}
    test_files = {int(p.stem.split("_")[-1]) for p in directory.glob("test_*.csv")}
    expected = set(range(FOLDS[dataset]))
    if train_files != expected or test_files != expected:
        raise ValueError(f"Unexpected split inventory for {dataset}")
    folds = []
    held_out = []
    for index in range(FOLDS[dataset]):
        train, validation = ids(directory / f"train_{index}.csv"), ids(
            directory / f"test_{index}.csv"
        )
        if set(train) & set(validation):
            raise ValueError(f"Train/validation overlap in {dataset}/{index}")
        folds.append(Fold(dataset, index, train, validation))
        held_out.extend(validation)
    if len(held_out) != len(set(held_out)):
        raise ValueError(f"Validation slides repeated across folds in {dataset}")
    return folds


def _index(group):
    key = group.attrs.get("_index", "_index")
    return _strings(group[key][:])


def _positions(source, desired, name):
    if len(source) != len(set(source)):
        raise ValueError(f"Duplicate {name} identifiers")
    lookup = {key: i for i, key in enumerate(source)}
    missing = set(desired) - set(lookup)
    if missing:
        raise ValueError(f"Missing {name}: {sorted(missing)[:5]}")
    return np.asarray([lookup[key] for key in desired], dtype=np.int64)


def load_slide(paths: DataConfig, dataset: str, slide: str, genes, *, with_targets=True):
    filename = Path(paths.feature_root) / dataset / paths.feature_encoder / "fp32" / f"{slide}.h5"
    with h5py.File(filename) as file:
        x = np.asarray(file["embeddings"][:], dtype=np.float32)
        coords = np.asarray(file["coords"][:], dtype=np.float32)
        barcodes = _strings(file["barcodes"][:])
    if x.ndim != 2 or coords.shape != (len(x), 2) or len(barcodes) != len(x):
        raise ValueError(f"Malformed feature arrays for {slide}")
    if not np.isfinite(x).all() or not np.isfinite(coords).all() or len(set(barcodes)) != len(x):
        raise ValueError(f"Invalid feature values or duplicate barcodes for {slide}")
    y = None
    in_tissue = np.ones(len(x), dtype=bool)
    if with_targets:
        with h5py.File(Path(paths.expression_root) / dataset / "adata" / f"{slide}.h5ad") as file:
            rows = _positions(_index(file["obs"]), barcodes, "barcode")
            columns = _positions(_index(file["var"]), genes, "gene")
            matrix = file["X"]
            if isinstance(matrix, h5py.Dataset):
                order = np.argsort(columns)
                raw = matrix[:, columns[order]][rows][:, np.argsort(order)]
            else:
                encoding = matrix.attrs["encoding-type"]
                if isinstance(encoding, bytes):
                    encoding = encoding.decode()
                constructor = {
                    "csr_matrix": sparse.csr_matrix,
                    "csc_matrix": sparse.csc_matrix,
                }.get(encoding)
                if constructor is None:
                    raise ValueError(f"Unsupported expression encoding: {encoding}")
                source = constructor(
                    (matrix["data"][:], matrix["indices"][:], matrix["indptr"][:]),
                    shape=tuple(matrix.attrs["shape"]),
                )
                raw = source[rows][:, columns].toarray()
            if "in_tissue" in file["obs"]:
                in_tissue = np.asarray(file["obs/in_tissue"][:][rows], dtype=bool)
        if not np.isfinite(raw).all() or (raw < 0).any():
            raise ValueError(f"Nonfinite or negative counts in {slide}")
        # Match the target definition and integer promotion of Scanpy log1p.
        if not np.issubdtype(raw.dtype, np.floating):
            raw = raw.astype(np.float64)
        y = np.log1p(raw).astype(np.float32)
    return Slide(slide, x, coords, barcodes, y, in_tissue)


def spatial_neighbors(coordinates, maximum):
    n = len(coordinates)
    if n == 0:
        raise ValueError("Empty slide")
    if n == 1:
        return np.zeros((1, 1), dtype=np.int64)
    width = min(maximum, n - 1)
    distances, indices = cKDTree(coordinates).query(coordinates, k=width + 1, workers=1)
    result = np.empty((n, width), dtype=np.int64)
    for i, (distance, index) in enumerate(zip(distances, indices)):
        keep = index != i
        index, distance = index[keep], distance[keep]
        order = np.lexsort((index, distance))
        result[i] = index[order][:width]
    return result


def fit_feature_statistics(slides, training_names):
    """Population moments from training-slide UNI only, weighted by spot count."""
    if not training_names or len(set(training_names)) != len(training_names):
        raise ValueError("Feature-statistics training slide IDs must be nonempty and unique")
    values = [slides[name].features for name in training_names]
    counts = np.asarray([len(x) for x in values], dtype=np.float64)
    if (counts <= 0).any():
        raise ValueError("Empty training slide")
    means = np.stack([x.mean(0, dtype=np.float64) for x in values])
    weights = counts / counts.sum()
    mean = weights @ means
    variances = np.stack([x.var(0, dtype=np.float64) for x in values])
    variance = weights @ (variances + (means - mean) ** 2)
    statistics = {
        "mean": mean,
        "std": np.maximum(np.sqrt(variance), 1e-6),
        "fit_slides": tuple(training_names),
    }
    return statistics


def normalize_features(x, mode="slide_zscore", statistics=None):
    """Transform X only; never estimate preprocessing from expression targets."""
    if mode != "train_zscore" or statistics is None:
        raise ValueError("Training-fold feature statistics are required")
    mean, std = np.asarray(statistics["mean"]), np.asarray(statistics["std"])
    if (
        mean.shape != (x.shape[1],)
        or std.shape != mean.shape
        or not np.isfinite(mean).all()
        or not np.isfinite(std).all()
        or (std <= 0).any()
    ):
        raise ValueError("Invalid feature statistics")
    return np.ascontiguousarray((x - mean) / std, dtype=np.float32)


def coarse_feature_mean(values, coordinates, count, maximum_distance):
    """Mean of valid wider neighbors; isolated points fall back to themselves.

    Sparse pooling avoids materializing [spots,128,1024] feature arrays. Valid
    neighbors are equally weighted, without overweighting center padding.
    """
    near = spatial_neighbors(coordinates, count)
    distances = np.linalg.norm(coordinates[:, None] - coordinates[near], axis=2)
    valid = (distances > 0) & (distances <= maximum_distance)
    counts = valid.sum(axis=1)
    rows, slots = np.nonzero(valid)
    columns = near[rows, slots]
    weights = (1 / counts[rows]).astype(np.float32)
    isolated = np.flatnonzero(counts == 0)
    operator = sparse.csr_matrix(
        (
            np.concatenate([weights, np.ones(len(isolated), dtype=np.float32)]),
            (np.concatenate([rows, isolated]), np.concatenate([columns, isolated])),
        ),
        shape=(len(values), len(values)),
    )
    return np.asarray(operator @ values, dtype=np.float32)


def positive_spacing(distances):
    positive = np.where(distances > 0, distances, np.inf).min(axis=1)
    positive = positive[np.isfinite(positive)]
    return float(np.median(positive)) if len(positive) else 0.0


def make_model_contexts(slide: Slide, model, feature_normalization="slide_zscore", statistics=None):
    # Same feature-only graph in training and label-free inference. Keep each
    # neighbor separate until after its nonlinear encoder, rather than pooling UNI.
    center = normalize_features(slide.features, feature_normalization, statistics)[:, None]
    n = len(center)
    near = spatial_neighbors(slide.coordinates, model.graph_neighbors)
    distances = np.linalg.norm(slide.coordinates[:, None] - slide.coordinates[near], axis=2)
    spacing = positive_spacing(distances)
    keep = (distances > 0) & (distances <= model.graph_radius * spacing)
    # Out-of-radius/absent neighbors use the center. Isolated spots consequently
    # have a well-defined self-only representation, without bridging tissue gaps.
    neighbors = np.broadcast_to(np.arange(n)[:, None], (n, model.graph_neighbors)).copy()
    neighbors[:, : near.shape[1]] = np.where(keep, near, np.arange(n)[:, None])
    normalized = center[:, 0]
    parts = [center, normalized[neighbors]]
    if model.coarse_neighbors:
        coarse = coarse_feature_mean(
            normalized, slide.coordinates, model.coarse_neighbors, model.coarse_radius * spacing
        )
        parts.append(coarse[:, None])
    return np.ascontiguousarray(np.concatenate(parts, axis=1)), neighbors
