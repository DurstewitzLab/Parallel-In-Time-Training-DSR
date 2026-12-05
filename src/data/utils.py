"""Data utility functions."""

from pathlib import Path
from typing import Optional, Sequence

import numpy as np


def subset_observed_dims(data, observed_dims: Optional[Sequence[int]]):
    """Subset the last axis of ``data`` to the given feature indices.

    Accepts arrays with shape ``(time, features)`` or ``(n_traj, time, features)``.
    Returns ``data`` unchanged when ``observed_dims`` is ``None``.
    """
    if observed_dims is None:
        return data
    idx = [int(i) for i in observed_dims]
    if len(idx) == 0:
        raise ValueError("data.observed_dims must be non-empty or null")
    if data.ndim not in (2, 3):
        raise ValueError(
            f"Expected data with shape (time, features) or (n_traj, time, features), got {data.shape}."
        )
    feat = data.shape[-1]
    if any(i < 0 or i >= feat for i in idx):
        raise ValueError(
            f"observed_dims {idx} out of bounds for feature dim {feat}"
        )
    return data[..., idx]


def load_array(path: str, name: str):
    """Load a numpy-compatible array and attach a clear name to path errors."""
    array_path = Path(path)
    if not array_path.exists():
        raise FileNotFoundError(f"{name} file not found: {array_path}")
    return np.load(array_path)


def validate_external_inputs(externals, reference_data, name: str = "externals"):
    """Validate external inputs aligned 1:1 with a reference trajectory array.

    Both arrays must use the same 2D/3D convention and have identical leading
    shape. The final axis of ``externals`` is the external-input dimension.
    """
    if externals.ndim not in (2, 3):
        raise ValueError(
            f"Expected {name} with shape (time, ext_dim) or "
            f"(n_traj, time, ext_dim), got {externals.shape}."
        )
    if reference_data.ndim not in (2, 3):
        raise ValueError(
            "Expected reference data with shape (time, features) or "
            f"(n_traj, time, features), got {reference_data.shape}."
        )
    if externals.ndim != reference_data.ndim:
        raise ValueError(
            f"{name} ndim ({externals.ndim}) must match reference data ndim "
            f"({reference_data.ndim})."
        )
    if externals.shape[:-1] != reference_data.shape[:-1]:
        raise ValueError(
            f"{name} leading shape {externals.shape[:-1]} must match "
            f"reference data leading shape {reference_data.shape[:-1]}."
        )
    return externals


def validate_externals_dim(
    externals,
    configured_dim: Optional[int],
    config_key: str,
) -> int:
    """Require model externals_dim to match an external-input array."""
    actual_dim = int(externals.shape[-1])
    if configured_dim is None or int(configured_dim) <= 0:
        raise ValueError(
            f"{config_key} must be set to {actual_dim} when external inputs "
            "are configured."
        )
    configured_dim = int(configured_dim)
    if configured_dim != actual_dim:
        raise ValueError(
            f"{config_key} ({configured_dim}) != external input dimension "
            f"({actual_dim})."
        )
    return configured_dim


def get_model_externals_dim(config, training_method: str):
    """Return the externals_dim config value/key for the active model family."""
    if training_method == "ssm_parallel":
        return (
            config.model.recurrent.get("externals_dim", None),
            "model.recurrent.externals_dim",
        )
    return config.model.get("externals_dim", None), "model.externals_dim"


def select_trajectory(array, traj_index: int, name: str):
    """Return a single trajectory from a 2D or 3D time-series array."""
    if array.ndim == 3:
        if not (0 <= traj_index < array.shape[0]):
            raise ValueError(
                f"data.eval_traj_index ({traj_index}) out of bounds for "
                f"{name} with {array.shape[0]} trajectories."
            )
        return array[traj_index]
    if array.ndim == 2:
        return array
    raise ValueError(
        f"Expected {name} with shape (time, features) or "
        f"(n_traj, time, features), got {array.shape}."
    )
