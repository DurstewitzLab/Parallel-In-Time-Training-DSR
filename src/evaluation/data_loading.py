"""Shared loading and validation for evaluation trajectories and externals."""

from pathlib import Path
from typing import Optional, Union

import numpy as np

from ..data import (
    get_model_externals_dim,
    load_array,
    select_trajectory,
    subset_observed_dims,
    validate_external_inputs,
    validate_externals_dim,
)

PathLike = Union[str, Path]


def _resolve_path(path: PathLike, root: Optional[Path]) -> Path:
    resolved = Path(path)
    if not resolved.is_absolute() and root is not None:
        resolved = root / resolved
    return resolved


def resolve_eval_data_path(
    config,
    override: Optional[PathLike] = None,
    *,
    root: Optional[Path] = None,
) -> Path:
    """Resolve eval data from an override, ``eval_path``, then ``path``."""
    data_cfg = config.get("data", {})
    raw_path = (
        override
        if override is not None
        else data_cfg.get("eval_path", None) or data_cfg.get("path", None)
    )
    if raw_path is None:
        raise ValueError(
            "No eval data path configured. Pass an eval data path or set "
            "data.eval_path / data.path in the run config."
        )

    path = _resolve_path(raw_path, root)
    if not path.exists():
        raise FileNotFoundError(f"Eval data file not found: {path}")
    return path


def resolve_eval_externals_path(
    config,
    eval_data_path: PathLike,
    override: Optional[PathLike] = None,
    *,
    root: Optional[Path] = None,
) -> Optional[Path]:
    """Resolve eval externals while avoiding train/eval data mismatches.

    ``data.eval_externals_path`` applies to any eval dataset. The training
    ``data.externals_path`` is only reused when the selected eval data is
    ``data.path`` itself.
    """
    data_cfg = config.get("data", {})
    raw_path = override
    if raw_path is None:
        raw_path = data_cfg.get("eval_externals_path", None)
    if raw_path is None:
        train_data_raw = data_cfg.get("path", None)
        train_ext_raw = data_cfg.get("externals_path", None)
        if train_data_raw is not None and train_ext_raw is not None:
            selected_data = _resolve_path(eval_data_path, root).resolve()
            train_data = _resolve_path(train_data_raw, root).resolve()
            if selected_data == train_data:
                raw_path = train_ext_raw

    if raw_path is None:
        return None

    path = _resolve_path(raw_path, root)
    if not path.exists():
        raise FileNotFoundError(f"Eval externals file not found: {path}")
    return path


def _validate_extended_externals(
    externals: np.ndarray,
    reference_data: np.ndarray,
    required_length: int,
    *,
    name: str,
) -> None:
    """Validate externals that may extend beyond measured eval data."""
    if required_length < reference_data.shape[-2]:
        raise ValueError(
            f"required externals length ({required_length}) must be at least "
            f"the eval data length ({reference_data.shape[-2]})."
        )
    if externals.ndim not in (2, 3):
        raise ValueError(
            f"Expected {name} with shape (time, ext_dim) or "
            f"(n_traj, time, ext_dim), got {externals.shape}."
        )
    if externals.ndim != reference_data.ndim:
        raise ValueError(
            f"{name} ndim ({externals.ndim}) must match reference data ndim "
            f"({reference_data.ndim})."
        )
    if externals.ndim == 3 and externals.shape[0] != reference_data.shape[0]:
        raise ValueError(
            f"{name} trajectory count ({externals.shape[0]}) must match "
            f"reference data trajectory count ({reference_data.shape[0]})."
        )
    if externals.shape[-2] < required_length:
        raise ValueError(
            f"{name} time length {externals.shape[-2]} is insufficient for "
            f"the requested rollout length {required_length}."
        )


def prepare_eval_arrays(
    config,
    data: np.ndarray,
    externals: Optional[np.ndarray] = None,
    *,
    required_externals_length: Optional[int] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Validate and select one eval trajectory and its optional externals."""
    data = np.asarray(data)
    traj_index = int(config.get("data", {}).get("eval_traj_index", 0))
    trajectory = select_trajectory(data, traj_index, "eval data")

    if externals is None:
        return trajectory, None

    externals = np.asarray(externals)
    if required_externals_length is None:
        validate_external_inputs(externals, data, name="eval externals")
    else:
        _validate_extended_externals(
            externals,
            data,
            required_externals_length,
            name="eval externals",
        )

    method = config.get("training", {}).get("method", "ssm_parallel")
    configured_dim, config_key = get_model_externals_dim(config, method)
    validate_externals_dim(externals, configured_dim, config_key)
    selected_externals = select_trajectory(
        externals, traj_index, "eval externals"
    )
    if required_externals_length is not None:
        selected_externals = selected_externals[:required_externals_length]
    return trajectory, selected_externals


def load_eval_arrays(
    config,
    eval_data_path: PathLike,
    eval_externals_path: Optional[PathLike] = None,
    *,
    required_externals_length: Optional[int] = None,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Load eval data and optional externals as selected 2D trajectories."""
    data = load_array(str(eval_data_path), "Eval data")
    data = subset_observed_dims(
        data, config.get("data", {}).get("observed_dims", None)
    )
    externals = (
        load_array(str(eval_externals_path), "Eval externals")
        if eval_externals_path is not None
        else None
    )
    return prepare_eval_arrays(
        config,
        data,
        externals,
        required_externals_length=required_externals_length,
    )
