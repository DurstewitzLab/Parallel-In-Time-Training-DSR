"""Load trained models from checkpoints or run directories."""

from pathlib import Path
from typing import Optional, Union

import jax
import equinox as eqx
from omegaconf import DictConfig, OmegaConf

from ..models.factory import create_gtf_model, create_lin_ssm_model
from ..utils.storage import get_latest_checkpoint, load_checkpoint


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    config: Union[DictConfig, dict],
    obs_dim: int,
) -> eqx.Module:
    """Build model skeleton from config, load weights from checkpoint.

    Args:
        checkpoint_path: Path to checkpoint .eqx file.
        config: Full training config (DictConfig or dict). Used to infer
            training.method and model structure.
        obs_dim: Observation dimension.

    Returns:
        Loaded model (SSM Sequential or GTF/DEER shPLRNN).
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    checkpoint_path = Path(checkpoint_path)

    method = config.get("training", {}).get("method", "ssm_parallel")
    key = jax.random.PRNGKey(0)

    if method == "ssm_parallel":
        model = create_lin_ssm_model(key, config.model, obs_dim)
    elif method in ("gtf", "gtf_deer"):
        model = create_gtf_model(key, config.model, obs_dim)
    else:
        raise ValueError(
            f"Unknown training method: {method}. "
            f"Expected 'ssm_parallel', 'gtf', or 'gtf_deer'."
        )

    model = load_checkpoint(checkpoint_path, model)
    return model


def load_model_from_run(
    run_dir: Union[str, Path],
    obs_dim: int,
    config: Optional[Union[DictConfig, dict]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
) -> eqx.Module:
    """Load model from a run directory (config and checkpoints).

    If config is None, loads from run_dir/config.yaml. If checkpoint_path
    is None, uses the latest checkpoint in run_dir/checkpoints/.

    Args:
        run_dir: Path to run directory (contains config.yaml and checkpoints/).
        obs_dim: Observation dimension.
        config: Optional config; if None, loaded from run_dir/config.yaml.
        checkpoint_path: Optional path to specific checkpoint; if None,
            latest checkpoint in run_dir/checkpoints/ is used.

    Returns:
        Loaded model.
    """
    run_dir = Path(run_dir)
    if config is None:
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Config not found at {config_path}. "
                "Either provide config or ensure the run directory contains config.yaml."
            )
        config = OmegaConf.load(config_path)

    if checkpoint_path is None:
        checkpoint_dir = run_dir / "checkpoints"
        checkpoint_path = get_latest_checkpoint(checkpoint_dir)
        if checkpoint_path is None:
            raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}.")

    return load_model_from_checkpoint(checkpoint_path, config, obs_dim)
