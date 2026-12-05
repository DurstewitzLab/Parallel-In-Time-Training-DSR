"""Generate predictions from loaded models for evaluation."""

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..models.factory import get_reformulated_class
from ..solvers.gtf import gtf_deer_P_matrices, gtf_deer_solve, gtf_seq_solve
from ..training.helpers import (
    obs_forcing_kwargs,
    resolve_warmup_steps,
    unpack_gtf_model,
)


@dataclass(frozen=True)
class WarmupPlotData:
    """Warmup-phase outputs retained for full-trajectory TensorBoard plots."""

    warmup_steps: int
    y_pred_warmup: jnp.ndarray  # (W, obs_dim), empty when W=0
    z_warmup: jnp.ndarray  # (W, latent_dim), empty when W=0


def validate_distributed_devices_from_config(
    config: Union[DictConfig, dict],
) -> int:
    """Validate an already-initialized JAX runtime for distributed DEER.

    Device visibility must be established by the process entry point before
    importing JAX. This helper intentionally validates rather than mutating
    ``CUDA_VISIBLE_DEVICES`` after backend initialization.
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    deer_cfg = config.get("training", {}).get("deer", {})
    scan_backend = deer_cfg.get("scan_backend", "local")
    if scan_backend != "distributed":
        return 1

    configured_devices = config.get("device", None)
    if not (
        isinstance(configured_devices, (list, tuple))
        or OmegaConf.is_list(configured_devices)
    ):
        raise ValueError(
            "Distributed DEER requires `device` to be a list of at least two GPUs."
        )
    expected = len(configured_devices)
    if expected < 2:
        raise ValueError("Distributed DEER requires at least two devices.")
    available = jax.devices()
    if len(available) != expected:
        raise RuntimeError(
            f"Configured {expected} distributed DEER devices, but JAX initialized "
            f"{len(available)}: {available}. Set device visibility before importing JAX "
            "(for eval_scripts/evaluate.py, pass --device as a comma-separated list)."
        )
    return expected


def _empty_warmup_plot_data(
    obs_dim: int, latent_dim: int
) -> WarmupPlotData:
    return WarmupPlotData(
        warmup_steps=0,
        y_pred_warmup=jnp.zeros((0, obs_dim)),
        z_warmup=jnp.zeros((0, latent_dim)),
    )


def deer_solve_kwargs_from_config(config: Union[DictConfig, dict]) -> dict:
    """Kwargs for ``gtf_deer_solve`` aligned with ``training.deer`` (same as training loss)."""
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    deer_cfg = config.get("training", {}).get("deer", None)
    if deer_cfg is None:
        d: dict = {}
    else:
        d = OmegaConf.to_container(deer_cfg, resolve=True)
    scan_backend = d.get("scan_backend", "local")
    if scan_backend == "distributed":
        scan_num_devices = validate_distributed_devices_from_config(config)
    else:
        scan_num_devices = 1
    return {
        "quasi": d.get("quasi", False),
        "use_custom_jacobian": d.get("use_custom_jacobian", False),
        "targets_as_init": d.get("targets_as_init", True),
        "scan_backend": scan_backend,
        "scan_num_devices": scan_num_devices,
        "freeze_prefix": d.get("freeze_prefix", False),
        "tol": None if d.get("tol") is None else float(d["tol"]),
    }


def _z0_from_first_point(model, method: str, y0: jnp.ndarray) -> jnp.ndarray:
    """Latent state of a single observation for GTF models (warmup_steps=0).

    The returned state corresponds to ``y0`` itself (``obs_model.inverse_map``).
    SSM evaluation with warmup_steps=0 instead generates from the model's
    default initial state.

    Args:
        model: Loaded GTF model ``(rnn, LinearObs)``.
        method: Training method string (``gtf`` or ``gtf_deer``).
        y0: Single observation of shape (obs_dim,).

    Returns:
        Initial latent state of shape (latent_dim,).
    """
    if method == "ssm_parallel":
        raise ValueError("_z0_from_first_point is only defined for GTF models.")
    _, obs_model = unpack_gtf_model(model)
    return obs_model.inverse_map(y0)


def _generate_from_predictive_state(
    reformulated_model,
    z0: jnp.ndarray,
    length: int,
    s: Optional[jnp.ndarray] = None,
    process_noise_std: float = 0.0,
    key: Optional[jax.Array] = None,
) -> jnp.ndarray:
    """Generate states when ``z0`` already predicts the first target sample."""
    if length <= 0:
        return z0[None, ...][:0]
    if length == 1:
        return z0[None, ...]

    s_future = s[: length - 1] if s is not None else None
    z_future = reformulated_model.generate(
        T=length - 1,
        z0=z0,
        s=s_future,
        process_noise_std=process_noise_std,
        key=key,
    )
    return jnp.concatenate([z0[None, ...], z_future], axis=0)


def _validate_eval_externals(ext: jnp.ndarray, target_len: int) -> jnp.ndarray:
    """Validate eval externals aligned 1:1 with eval_data."""
    if ext.ndim != 2:
        raise ValueError(
            "eval_externals must have shape (time, externals_dim). "
            f"Got {tuple(ext.shape)}."
        )
    if ext.shape[0] != target_len:
        raise ValueError(
            f"eval_externals time length {ext.shape[0]} must match "
            f"eval_data length {target_len}."
        )
    return ext


def get_gtf_eval_predictions(
    model,
    eval_data: Union[np.ndarray, jnp.ndarray],
    config: Union[DictConfig, dict],
    method: str,
    eval_externals: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    warmup_steps: Optional[int] = None,
    process_noise_std: float = 0.0,
    key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, WarmupPlotData]:
    """Get (eval_traj_compare, y_pred, z_latent, plot_data) for GTF/GTF+DEER eval.

    Shared logic used by get_predictions and by trainers for TensorBoard logging.
    When eval_warmup_steps is 0, z0 is set from the first observation via
    obs_model.inverse_map(y0), matching the prediction pipeline.

    Args:
        model: (rnn, obs_model) tuple or bare rnn.
        eval_data: Evaluation trajectory (T, obs_dim).
        config: Full training config.
        method: "gtf" or "gtf_deer".
        eval_externals: Optional externals aligned 1:1 with ``eval_data``.
        warmup_steps: Override for context length. If None, uses
            ``resolve_warmup_steps(config, for_eval=True)``.
        process_noise_std: Standard deviation of additive isotropic Gaussian
            process noise injected at each autonomous latent transition step.
        key: PRNG key required when ``process_noise_std > 0``.

    Returns:
        (eval_traj_compare, y_pred, z_latent, plot_data). Metrics use the first
        three arrays (post-warmup slice); plot_data holds warmup outputs for plots.
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    eval_traj_jax = jnp.asarray(eval_data)
    if eval_traj_jax.ndim != 2:
        raise ValueError(
            "get_gtf_eval_predictions expects eval_data with shape (time, obs_dim). "
            f"Got shape {tuple(eval_traj_jax.shape)}."
        )
    trajectory_length = eval_traj_jax.shape[0]
    obs_dim = eval_traj_jax.shape[1]

    ext_jax = None
    if eval_externals is not None:
        ext_jax = jnp.asarray(eval_externals)
        ext_jax = _validate_eval_externals(ext_jax, trajectory_length)

    rnn, obs_model = unpack_gtf_model(model)
    obs_kwargs = obs_forcing_kwargs(obs_model)

    if warmup_steps is None:
        eval_warmup_steps = resolve_warmup_steps(config, for_eval=True)
    else:
        eval_warmup_steps = int(warmup_steps)
    z_warmup = None

    if eval_warmup_steps > 0:
        warmup_ext = ext_jax[:eval_warmup_steps] if ext_jax is not None else None
        if method == "gtf":
            warmup_data = eval_traj_jax[:eval_warmup_steps]
            z_warmup = gtf_seq_solve(
                rnn,
                warmup_data,
                inputs=warmup_ext,
                alpha=1.0,
                **obs_kwargs,
            )
            z0 = z_warmup[-1]
        else:
            warmup_window = eval_traj_jax[: eval_warmup_steps + 1]
            deer_kw = deer_solve_kwargs_from_config(config)
            z_warmup, _ = gtf_deer_solve(
                rnn,
                warmup_window,
                inputs=warmup_ext,
                alpha=1.0,
                **obs_kwargs,
                **deer_kw,
            )
            z0 = z_warmup[-1]
    else:
        z0 = _z0_from_first_point(model, method, eval_traj_jax[0])

    gen_length = trajectory_length - eval_warmup_steps
    gen_ext = ext_jax[eval_warmup_steps:] if ext_jax is not None else None
    # z0 corresponds to eval[eval_warmup_steps]: the warmup prediction, or the
    # state of eval[0] itself when there is no warmup.
    z_latent = _generate_from_predictive_state(
        rnn,
        z0,
        gen_length,
        s=gen_ext,
        process_noise_std=process_noise_std,
        key=key,
    )
    y_pred = obs_model(z_latent)
    eval_traj_compare = eval_traj_jax[eval_warmup_steps:]
    if eval_warmup_steps > 0:
        plot_data = WarmupPlotData(
            warmup_steps=eval_warmup_steps,
            y_pred_warmup=obs_model(z_warmup),
            z_warmup=z_warmup,
        )
    else:
        plot_data = _empty_warmup_plot_data(obs_dim, z_latent.shape[1])
    return eval_traj_compare, y_pred, z_latent, plot_data


def get_predictions_with_latent(
    model,
    eval_data: Union[np.ndarray, jnp.ndarray],
    config: Union[DictConfig, dict],
    eval_externals: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    process_noise_std: float = 0.0,
    key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, WarmupPlotData]:
    """Get (ground_truth_slice, predicted_trajectory, latent_trajectory, plot_data).

    Dispatches on config.training.method (ssm_parallel vs gtf vs gtf_deer).
    Uses the same warmup and generation logic as the trainers: gtf uses
    sequential solve for warmup, gtf_deer uses DEER solve for warmup.

    Args:
        model: Loaded model (Sequential for SSM, shPLRNN for GTF/DEER).
        eval_data: Evaluation trajectory of shape (T, obs_dim).
        config: Full training config.
        eval_externals: Optional externals aligned 1:1 with ``eval_data``.
        process_noise_std: Standard deviation of additive isotropic Gaussian
            process noise injected at each autonomous latent transition step.
        key: PRNG key required when ``process_noise_std > 0``.

    Returns:
        (eval_traj_compare, y_pred, z_latent, plot_data) JAX arrays. Metrics
        use the first three (post-warmup); plot_data holds warmup outputs.
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    eval_traj_jax = jnp.asarray(eval_data)
    if eval_traj_jax.ndim != 2:
        raise ValueError(
            "get_predictions expects eval_data with shape (time, obs_dim). "
            f"Got shape {tuple(eval_traj_jax.shape)}."
        )
    trajectory_length = eval_traj_jax.shape[0]
    obs_dim = eval_traj_jax.shape[1]
    method = config.get("training", {}).get("method", "ssm_parallel")

    ext_jax = None
    if eval_externals is not None:
        ext_jax = jnp.asarray(eval_externals)
        ext_jax = _validate_eval_externals(ext_jax, trajectory_length)

    if method == "ssm_parallel":
        recurrent = model[0]
        obs = model[1]
        obs_name = config.model.obs.name
        ReformulatedClass = get_reformulated_class(obs_name)
        reformulated_model = ReformulatedClass.from_ssm(recurrent, obs)

        warmup_steps = resolve_warmup_steps(config, for_eval=True)
        z_warmup = None
        if warmup_steps > 0:
            if warmup_steps >= trajectory_length:
                raise ValueError(
                    f"warmup_steps ({warmup_steps}) must be less than "
                    f"eval trajectory length ({trajectory_length})"
                )
            warmup_data = eval_traj_jax[:warmup_steps]
            warmup_ext = ext_jax[:warmup_steps] if ext_jax is not None else None
            z_warmup = recurrent(warmup_data, s=warmup_ext)
            z0 = z_warmup[-1]

        gen_length = trajectory_length - warmup_steps
        gen_ext = ext_jax[warmup_steps:] if ext_jax is not None else None
        if warmup_steps > 0:
            z_latent = _generate_from_predictive_state(
                reformulated_model,
                z0,
                gen_length,
                s=gen_ext,
                process_noise_std=process_noise_std,
                key=key,
            )
        else:
            z_latent = reformulated_model.generate(
                T=gen_length,
                z0=None,
                s=gen_ext,
                process_noise_std=process_noise_std,
                key=key,
            )
        y_pred = obs(z_latent)
        if warmup_steps > 0:
            plot_data = WarmupPlotData(
                warmup_steps=warmup_steps,
                y_pred_warmup=obs(z_warmup),
                z_warmup=z_warmup,
            )
        else:
            plot_data = _empty_warmup_plot_data(obs_dim, z_latent.shape[1])
        return eval_traj_jax[warmup_steps:], y_pred, z_latent, plot_data

    # GTF / GTF+DEER: use shared helper (same z0 logic as trainer eval).
    if method in ("gtf", "gtf_deer"):
        return get_gtf_eval_predictions(
            model,
            eval_data,
            config,
            method,
            eval_externals=eval_externals,
            process_noise_std=process_noise_std,
            key=key,
        )

    else:
        raise ValueError(
            f"Unknown training method: {method}. "
            f"Expected 'ssm_parallel', 'gtf', or 'gtf_deer'."
        )


def get_predictions(
    model,
    eval_data: Union[np.ndarray, jnp.ndarray],
    config: Union[DictConfig, dict],
    eval_externals: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    process_noise_std: float = 0.0,
    key: Optional[jax.Array] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Get (ground_truth_slice, predicted_trajectory) for evaluation."""
    eval_traj_compare, y_pred, _, _ = get_predictions_with_latent(
        model,
        eval_data,
        config,
        eval_externals=eval_externals,
        process_noise_std=process_noise_std,
        key=key,
    )
    return eval_traj_compare, y_pred


def get_gtf_deer_forced_predictions(
    model,
    window: Union[np.ndarray, jnp.ndarray],
    config: Union[DictConfig, dict],
    *,
    alpha: float,
    warmup_steps: int = 0,
    externals: Optional[Union[np.ndarray, jnp.ndarray]] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Forced GTF-DEER forward pass for a single contiguous observation window.

    Mirrors the training solve (warmup ``alpha=1``, then the provided ``alpha``).

    Args:
        model: ``(rnn, obs_model)`` tuple.
        window: Contiguous observations of shape ``(T + 1, obs_dim)``.
        config: Full training config (for DEER solver kwargs).
        alpha: Post-warmup teacher-forcing strength.
        warmup_steps: Initial steps forced with ``alpha=1``.
        externals: Optional aligned externals of shape ``(T + 1, externals_dim)``.

    Returns:
        ``(ground_truth, y_forced, newton_iters)`` where ``ground_truth`` and
        ``y_forced`` have shape ``(T, obs_dim)`` and ``newton_iters`` is scalar.
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    data = jnp.asarray(window)
    if data.ndim != 2:
        raise ValueError(
            "get_gtf_deer_forced_predictions expects window with shape "
            f"(T + 1, obs_dim). Got shape {tuple(data.shape)}."
        )
    T = data.shape[0] - 1
    if T < 1:
        raise ValueError(
            "get_gtf_deer_forced_predictions requires window length >= 2."
        )
    W = int(warmup_steps)
    if W < 0 or W > T:
        raise ValueError(
            f"warmup_steps ({W}) must be in [0, T={T}]."
        )

    ext = None
    if externals is not None:
        ext = jnp.asarray(externals)
        if ext.ndim != 2 or ext.shape[0] != data.shape[0]:
            raise ValueError(
                "externals must have shape (T + 1, externals_dim) matching window. "
                f"Got {tuple(ext.shape)} vs window {tuple(data.shape)}."
            )
        ext = ext[:-1]

    rnn, obs_model = unpack_gtf_model(model)
    obs_kwargs = obs_forcing_kwargs(obs_model)
    forcing = data
    deer_kw = deer_solve_kwargs_from_config(config)

    a = jnp.asarray(alpha, dtype=float).reshape(())
    if W > 0:
        alpha_t = jnp.concatenate(
            [
                jnp.ones((W,), dtype=float),
                jnp.full((T - W,), a, dtype=float),
            ]
        )
        P_t = gtf_deer_P_matrices(
            obs_kwargs["B_pinv"],
            obs_kwargs["obs_B"],
            a,
            T,
            dtype=forcing.dtype,
            warmup_steps=W,
        )
    else:
        alpha_t = a
        P_t = gtf_deer_P_matrices(
            obs_kwargs["B_pinv"],
            obs_kwargs["obs_B"],
            a,
            T,
            dtype=forcing.dtype,
            warmup_steps=None,
        )

    states, newton_iters = gtf_deer_solve(
        rnn,
        forcing,
        inputs=ext,
        alpha=alpha_t,
        P_t=P_t,
        **obs_kwargs,
        **deer_kw,
    )
    y_forced = obs_model(states)
    return data[1:], y_forced, newton_iters
