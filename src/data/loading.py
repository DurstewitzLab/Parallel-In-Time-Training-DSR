"""Load and validate training data for the entry points (train.py, grid_search.py)."""

from pathlib import Path
from typing import Optional, Tuple

import jax.numpy as jnp
from omegaconf import DictConfig

from .dataset import TimeSeriesDataset
from .utils import (
    get_model_externals_dim,
    load_array,
    subset_observed_dims,
    validate_external_inputs,
    validate_externals_dim,
)


def load_training_data(
    config: DictConfig, training_method: str
) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
    """Load ``data.path`` and optional ``data.externals_path``.

    Applies ``data.observed_dims`` and checks that external inputs are aligned
    with the data and match the model's ``externals_dim``.

    Returns:
        ``(data, externals)`` with shapes ``(T, N)`` or ``(S, T, N)``;
        ``externals`` is None when no external inputs are configured.
    """
    data_path = Path(config.data.path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data file not found: {data_path}")
    data = jnp.load(str(data_path))
    if data.ndim not in (2, 3):
        raise ValueError(
            "Expected data with shape (time, features) or "
            f"(n_traj, time, features), got {data.shape}."
        )
    data = subset_observed_dims(data, config.data.get("observed_dims", None))

    externals = None
    externals_path = config.data.get("externals_path", None)
    if externals_path:
        externals_np = load_array(externals_path, "Externals")
        validate_external_inputs(externals_np, data, name="externals")
        cfg_ext_dim, cfg_ext_key = get_model_externals_dim(config, training_method)
        validate_externals_dim(externals_np, cfg_ext_dim, cfg_ext_key)
        externals = jnp.asarray(externals_np)
    return data, externals


def build_training_dataset(
    config: DictConfig,
    data: jnp.ndarray,
    externals: Optional[jnp.ndarray],
    warmup_steps: int,
) -> TimeSeriesDataset:
    """Create the training dataset; windows have ``warmup_steps + sequence_length`` steps."""
    return TimeSeriesDataset(
        data=data,
        batch_size=config.training.batch_size,
        sequence_length=int(warmup_steps) + config.training.sequence_length,
        noise_std=float(config.data.get("noise_std", 0.0)),
        externals=externals,
    )
