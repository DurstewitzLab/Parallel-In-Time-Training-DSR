"""Single entry point for running the evaluation pipeline."""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from omegaconf import DictConfig, OmegaConf

from .data_loading import load_eval_arrays, resolve_eval_externals_path
from .load_model import load_model_from_run
from .predictions import get_predictions, validate_distributed_devices_from_config
from .metrics import evaluate_metrics


def run_evaluation_pipeline(
    run_dir: Union[str, Path],
    eval_data_path: Union[str, Path],
    config: Optional[Union[DictConfig, dict]] = None,
    checkpoint_path: Optional[Union[str, Path]] = None,
    metric_names: Optional[List[str]] = None,
    metric_kwargs_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
    eval_externals_path: Optional[Union[str, Path]] = None,
    **metric_kwargs: Any,
) -> Dict[str, Any]:
    """Load model and eval data, generate predictions, compute metrics.

    Config is loaded from run_dir/config.yaml when config is None.

    Args:
        run_dir: Path to run directory (config.yaml and checkpoints/).
        eval_data_path: Path to evaluation data .npy with shape
            (T, obs_dim) or (n_traj, T, obs_dim). For 3D input, one trajectory
            is selected via config.data.eval_traj_index.
        config: Optional config; if None, loaded from run_dir.
        checkpoint_path: Optional path to specific checkpoint; if None, latest.
        metric_names: Optional list of metric names; default state_space_divergence_gmm.
        metric_kwargs_by_name: Optional per-metric kwargs mapping:
            {"metric_name": {"kwarg": value, ...}, ...}.
        eval_externals_path: Optional aligned external-input .npy. When omitted,
            uses config.data.eval_externals_path, or config.data.externals_path
            when eval_data_path is config.data.path.
        **metric_kwargs: Shared kwargs passed to evaluate_metrics.

    Returns:
        Dict with keys: model, config, predictions (tuple of eval_traj_compare, y_pred), metrics.
    """
    run_dir = Path(run_dir)
    eval_data_path = Path(eval_data_path)
    if config is None:
        config_path = run_dir / "config.yaml"
        if not config_path.exists():
            raise FileNotFoundError(
                f"Config not found at {config_path}. Provide config or use a run dir with config.yaml."
            )
        config = OmegaConf.load(config_path)

    validate_distributed_devices_from_config(config)

    if metric_names is None:
        training_metrics = config.get("training", {}).get("metrics", None)
        if training_metrics is not None:
            metric_names = list(training_metrics)
    if metric_kwargs_by_name is None:
        training_metric_kwargs = config.get("training", {}).get("metric_kwargs", None)
        if training_metric_kwargs is not None:
            metric_kwargs_by_name = OmegaConf.to_container(
                training_metric_kwargs, resolve=True
            )

    resolved_externals_path = resolve_eval_externals_path(
        config,
        eval_data_path,
        eval_externals_path,
    )
    eval_data, eval_externals = load_eval_arrays(
        config,
        eval_data_path,
        resolved_externals_path,
    )
    obs_dim = eval_data.shape[-1]

    model = load_model_from_run(
        run_dir, obs_dim, config=config, checkpoint_path=checkpoint_path
    )
    eval_traj_compare, y_pred = get_predictions(
        model,
        eval_data,
        config,
        eval_externals=eval_externals,
    )
    metrics, _ = evaluate_metrics(
        eval_traj_compare,
        y_pred,
        metric_names=metric_names,
        metric_kwargs_by_name=metric_kwargs_by_name,
        **metric_kwargs,
    )

    return {
        "model": model,
        "config": config,
        "predictions": (eval_traj_compare, y_pred),
        "metrics": metrics,
    }
