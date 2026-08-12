"""Leakage-safe landmark augmentation for already-split human samples.

Horizontal mirroring is intentionally absent: semantic preservation has not
been established for the exact R0 response vocabulary.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np


def add_coordinate_noise(sequence: np.ndarray, rng: np.random.Generator,
                         std: float = 0.005) -> np.ndarray:
    result = sequence.astype(np.float32, copy=True)
    mask = result != 0.0
    noise = rng.normal(0.0, std, result.shape).astype(np.float32)
    result[mask] += noise[mask]
    return result


def temporal_resample(sequence: np.ndarray, rng: np.random.Generator,
                      minimum: float = 0.9, maximum: float = 1.1) -> np.ndarray:
    """Small monotonic speed variation without frame shuffling/duplication."""
    frames, dims = sequence.shape
    factor = float(rng.uniform(minimum, maximum))
    source_x = np.linspace(0.0, frames - 1, max(2, round(frames * factor)))
    target_x = np.linspace(0.0, frames - 1, frames)
    result = np.empty_like(sequence, dtype=np.float32)
    base_x = np.arange(frames)
    for dimension in range(dims):
        expanded = np.interp(source_x, base_x, sequence[:, dimension])
        result[:, dimension] = np.interp(target_x, source_x, expanded)
    return result


def augment_after_split(sequence: np.ndarray, source_sample_id: str,
                        copy_index: int) -> tuple[np.ndarray, str]:
    """Return deterministic augmentation and an auditable operation label."""
    seed_material = f"{source_sample_id}:{copy_index}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    result = temporal_resample(sequence, rng)
    result = add_coordinate_noise(result, rng)
    return result, "temporal_resample_0.9_1.1+coordinate_noise_0.005"


def assert_parent_split(parent_split: str, requested_split: str) -> None:
    if not parent_split or requested_split != parent_split:
        raise ValueError("augmentation must remain in its original parent's split")


def save_augmented(parent_path: Path, output_path: Path, source_sample_id: str,
                   copy_index: int, parent_split: str, requested_split: str) -> str:
    assert_parent_split(parent_split, requested_split)
    sequence = np.load(parent_path, allow_pickle=False)
    if sequence.shape != (30, 261) or not np.isfinite(sequence).all():
        raise ValueError("parent sample violates the 30x261 finite feature contract")
    augmented, operation = augment_after_split(sequence, source_sample_id, copy_index)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, augmented, allow_pickle=False)
    return operation
