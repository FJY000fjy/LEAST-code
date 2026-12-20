import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import hashlib
import json
from pathlib import Path
import random
import numpy as np
import torch


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_checkpoint(path, value):
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def save_predictions(path, **arrays):
    """Commit a complete prediction archive before marking a fold complete."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def configure_runtime(config):
    torch.set_num_threads(config.cpu_threads)
    seed_everything(config.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if config.precision == "bf16" and device.type == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 requested but unsupported; change the declared configuration")
    return device


def weight_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def _autocast(device, precision):
    return torch.autocast(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=precision == "bf16" and device.type == "cuda",
    )


def drop_input_channels(values, probability, generator, scope="independent"):
    """UNI-channel masks, independent or shared across one spot's contexts.

    Training only; inverted scaling preserves the input expectation. The
    augmentation RNG is separate from model dropout and training-order RNGs.
    shared_context broadcasts one [channels] mask across a sample's center,
    local neighbors, and regional feature; different samples remain independent.
    """
    if scope not in ("independent", "shared_context"):
        raise ValueError("Unknown input dropout scope")
    if probability == 0:
        return values
    if not 0 < probability < 1:
        raise ValueError("Input dropout must be in [0, 1)")
    shape = values.shape
    if scope == "shared_context":
        if values.ndim != 3:
            raise ValueError("Shared-context dropout expects [samples, contexts, channels]")
        shape = (values.shape[0], 1, values.shape[2])
    keep = torch.rand(shape, device=values.device, generator=generator) >= probability
    return values * keep / (1 - probability)
