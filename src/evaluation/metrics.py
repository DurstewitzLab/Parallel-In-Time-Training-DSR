"""Evaluate metrics between ground-truth and predicted trajectories."""

from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp

from ..metrics import get_metric


def evaluate_metrics(
    true_traj: jnp.ndarray,
    pred_traj: jnp.ndarray,
    metric_names: Optional[List[str]] = None,
    metric_kwargs_by_name: Optional[Dict[str, Dict[str, Any]]] = None,
    key: Optional[jax.Array] = None,
    **metric_kwargs: Any,
) -> Tuple[Dict[str, float], jax.Array]:
    """Compute metrics between true and predicted trajectories.

    Args:
        true_traj: Ground-truth trajectory (T, obs_dim).
        pred_traj: Predicted trajectory (T, obs_dim), same length as true_traj.
        metric_names: List of metric names (registry keys). If None, defaults to
            ["state_space_divergence_gmm"].
        metric_kwargs_by_name: Optional per-metric kwargs mapping:
            {"metric_name": {"kwarg": value, ...}, ...}.
            Per-metric kwargs override shared kwargs.
        key: Optional PRNG key for monte-carlo metrics; split per metric when needed.
        **metric_kwargs: Optional shared kwargs passed to all metrics.

    Returns:
        Tuple of (dict mapping metric name to float value, updated PRNG key).
    """
    if metric_names is None:
        metric_names = ["state_space_divergence_gmm"]
    if metric_kwargs_by_name is None:
        metric_kwargs_by_name = {}

    if key is None:
        key = jax.random.PRNGKey(0)
    results = {}
    for name in metric_names:
        fn = get_metric(name)
        call_kwargs = dict(metric_kwargs)
        call_kwargs.update(metric_kwargs_by_name.get(name, {}))
        if call_kwargs.get("method") == "monte-carlo" and "key" not in call_kwargs:
            key, metric_key = jax.random.split(key)
            call_kwargs["key"] = metric_key
        results[name] = float(fn(true_traj, pred_traj, **call_kwargs))
    return results, key
