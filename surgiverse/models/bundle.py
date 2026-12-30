"""Portable heads. No pickle, training rows or embedding banks."""
import hashlib
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save


def save_bundle(folder, config, tensors):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    weights = save({k: np.asarray(v, order="C") for k, v in tensors.items()})
    manifest = dict(config, format_version=1, sha256=hashlib.sha256(weights).hexdigest())
    (folder / "model.safetensors").write_bytes(weights)
    (folder / "config.json").write_text(json.dumps(manifest, indent=2) + "\n")


def load_bundle(folder):
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    weights = (folder / "model.safetensors").read_bytes()
    if config["format_version"] != 1 or hashlib.sha256(weights).hexdigest() != config["sha256"]:
        raise ValueError("Unsupported bundle or weights checksum mismatch")
    return config, load(weights)


def normalize(x):
    x = np.asarray(x, dtype=np.float32)
    lengths = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths == 0):
        raise ValueError("Expected finite nonzero features")
    return x / lengths

