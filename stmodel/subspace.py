"""Fixed input subspaces for shared/private morphology adaptation.

Expression bases come only from named training slides, using within-slide
centered ridge response directions. They are supervised constraints, not proof
of biological programs or label invariance.
"""

import numpy as np
from scipy.linalg import solve
import torch


def canonical_columns(vectors):
    signs = np.sign(vectors[np.abs(vectors).argmax(0), np.arange(vectors.shape[1])])
    return vectors * np.where(signs == 0, 1, signs)[None]


def fit_adapter_subspaces(slides, training_keys, panels, feature, target, rank, kind):
    if kind != "expression" or not isinstance(rank, int) or rank < 1:
        raise ValueError("Expected a positive-rank expression subspace")
    if not training_keys or len(set(training_keys)) != len(training_keys):
        raise ValueError("Unique training keys required")
    bases = []
    details = {}
    for d in panels:
        keys = [k for k in training_keys if k.startswith(d + "/")]
        names = [k.split("/", 1)[1] for k in keys]
        if (
            not keys
            or tuple(feature[d]["fit_slides"]) != tuple(names)
            or tuple(target[d]["fit_slides"]) != tuple(names)
        ):
            raise ValueError("Adapter statistics must match exactly the training fold")
        dimension = len(feature[d]["mean"])
        if rank > dimension:
            raise ValueError("Adapter rank exceeds UNI dimensions")
        xx = []
        yy = []
        for key in keys:
            slide = slides[key]
            if slide.targets is None:
                raise ValueError("Expression subspace requires training labels")
            valid = slide.in_tissue
            x = (slide.features[valid].astype(np.float64) - feature[d]["mean"]) / feature[d]["std"]
            y = slide.targets[valid].astype(np.float64)
            if len(x) < 2:
                raise ValueError("Insufficient tissue spots for expression subspace")
            # Remove an exactly representable reference before averaging:
            # constant labels must not acquire artificial numerical rank.
            y = y - y[:1]
            xx.append(x - x.mean(0))
            yy.append((y - y.mean(0)) / target[d]["std"])
        x = np.concatenate(xx)
        y = np.concatenate(yy)
        gram = x.T @ x / len(x)
        gram.flat[:: dimension + 1] += 1.0
        response = solve(gram, x.T @ y / len(x), assume_a="pos")
        u, s, _ = np.linalg.svd(response, full_matrices=False)
        threshold = max(response.shape) * np.finfo(np.float64).eps * (s[0] if len(s) else 0.0)
        available = int((s > threshold).sum())
        used = min(rank, available)
        basis = np.zeros((rank, dimension), dtype=np.float64)
        if used:
            basis[:used] = canonical_columns(u[:, :used]).T
        details[d] = {
            "fit_slides": names,
            "rank": used,
            "label_fit": True,
            "ridge_alpha": 1.0,
            "response_energy_retained": float(
                np.square(s[:used]).sum() / max(np.square(s).sum(), 1e-12)
            ),
        }
        bases.append(basis)
    return {
        "basis": torch.from_numpy(np.stack(bases)).float(),
        "datasets": list(panels),
        "rank": rank,
        "kind": kind,
        "details": details,
    }


def verify_adapter_state(saved, expected):
    if (saved is None) != (expected is None):
        raise ValueError("Adapter state changed")
    if expected is None:
        return
    if set(saved) != set(expected):
        raise ValueError("Adapter state fields changed")
    for key, value in expected.items():
        same = (
            torch.equal(saved[key].cpu(), value) if torch.is_tensor(value) else saved[key] == value
        )
        if not same:
            raise ValueError("Adapter state changed: " + key)
