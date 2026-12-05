"""Windowed forecast metrics: per-horizon and per-window RMSE."""

from typing import Optional, Union

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig, OmegaConf

from ..training.helpers import (
    obs_forcing_kwargs,
    resolve_warmup_steps,
    unpack_gtf_model,
)
from .predictions import (
    _generate_from_predictive_state,
    _z0_from_first_point,
    deer_solve_kwargs_from_config,
)
from ..models.factory import get_reformulated_class
from ..solvers.gtf import gtf_deer_solve, gtf_seq_solve


def _batched_forecast_from_warmup(
    model,
    config: DictConfig,
    warmup_batch: jnp.ndarray,
    H: int,
    target_start: Optional[jnp.ndarray] = None,
    s_warmup_batch: Optional[jnp.ndarray] = None,
    s_target_batch: Optional[jnp.ndarray] = None,
) -> jnp.ndarray:
    """Batched forecast over leading window axis.

    Runs a single vmapped, JIT-compiled forecast over all windows so per-window
    dispatch overhead is eliminated and the DEER Newton iterations can be run
    in parallel across windows on the GPU.

    Args:
        model: Loaded model.
        config: Full training config.
        warmup_batch: Stacked warmup windows of shape (B, W, obs_dim). May have W=0.
        H: Forecast horizon.
        target_start: First target observation per window, shape (B, obs_dim).
            Required for GTF with W=0 and for the GTF-DEER warmup, which
            solves on the warmup window plus this point (W transitions).
        s_warmup_batch: Optional externals aligned with warmup windows,
                        shape (B, W, externals_dim).
        s_target_batch: Optional externals aligned with the forecast horizon,
                        shape (B, H, externals_dim).

    Returns:
        Predicted observations of shape (B, H, obs_dim).
    """
    method = config.get("training", {}).get("method", "ssm_parallel")
    W = warmup_batch.shape[1]

    if method == "ssm_parallel":
        recurrent = model[0]
        obs = model[1]
        obs_name = config.model.obs.name
        ReformulatedClass = get_reformulated_class(obs_name)
        reformulated = ReformulatedClass.from_ssm(recurrent, obs)

        if W == 0:
            if s_target_batch is not None:
                z_latent = jax.vmap(
                    lambda s_: reformulated.generate(T=H, z0=None, s=s_)
                )(s_target_batch)
            else:
                z_single = reformulated.generate(T=H, z0=None)  # (H, M)
                z_latent = jnp.broadcast_to(
                    z_single, (warmup_batch.shape[0],) + z_single.shape
                )
        else:
            if s_warmup_batch is not None:
                warmup_latent = jax.vmap(
                    lambda x, s_: recurrent(x, s=s_)
                )(warmup_batch, s_warmup_batch)
            else:
                warmup_latent = jax.vmap(recurrent)(warmup_batch)  # (B, W, M)
            z0 = warmup_latent[:, -1]  # (B, M)
            if s_target_batch is not None:
                z_latent = jax.vmap(
                    lambda z, s_: _generate_from_predictive_state(
                        reformulated, z, H, s=s_
                    )
                )(z0, s_target_batch)
            else:
                z_latent = jax.vmap(
                    lambda z: _generate_from_predictive_state(
                        reformulated, z, H
                    )
                )(z0)
        return jax.vmap(obs)(z_latent)

    # GTF / GTF+DEER
    rnn, obs_model = unpack_gtf_model(model)
    obs_kwargs = obs_forcing_kwargs(obs_model)
    warmup_forcing = warmup_batch
    target_start_forcing = target_start

    if W == 0:
        z0 = jax.vmap(lambda y: _z0_from_first_point(model, method, y))(target_start)
    elif method == "gtf":

        if s_warmup_batch is not None:
            def solve_one(w, s_):
                return gtf_seq_solve(
                    rnn, w, inputs=s_, alpha=1.0, **obs_kwargs
                )

            states = jax.vmap(solve_one)(warmup_forcing, s_warmup_batch)
        else:
            def solve_one(w):
                return gtf_seq_solve(rnn, w, alpha=1.0, **obs_kwargs)

            states = jax.vmap(solve_one)(warmup_forcing)  # (B, W, M)
        z0 = states[:, -1]
    elif method == "gtf_deer":
        deer_kw = deer_solve_kwargs_from_config(config)
        # Append the first forecast target so the DEER warmup covers W
        # transitions and its last state predicts target[0], matching the
        # sequential solve and get_gtf_eval_predictions. DEER uses the appended
        # point only as Newton initial guess, so no target information leaks.
        warmup_window = jnp.concatenate(
            [warmup_forcing, target_start_forcing[:, None, :]], axis=1
        )  # (B, W+1, obs_dim)

        if s_warmup_batch is not None:

            def solve_one(d, sx):
                s_, _ = gtf_deer_solve(
                    rnn, d, inputs=sx, alpha=1.0, **obs_kwargs, **deer_kw
                )
                return s_

            states = jax.vmap(solve_one)(warmup_window, s_warmup_batch)
        else:

            def solve_one(d):
                s_, _ = gtf_deer_solve(rnn, d, alpha=1.0, **obs_kwargs, **deer_kw)
                return s_

            states = jax.vmap(solve_one)(warmup_window)  # (B, W, M)
        z0 = states[:, -1]
    else:
        raise ValueError(f"Unknown training method: {method!r}")

    # z0 corresponds to target[0]: the warmup prediction for W > 0, or the
    # state of target[0] itself for W = 0.
    if s_target_batch is not None:
        z_latent = jax.vmap(
            lambda z, s_: _generate_from_predictive_state(rnn, z, H, s=s_)
        )(z0, s_target_batch)
    else:
        z_latent = jax.vmap(
            lambda z: _generate_from_predictive_state(rnn, z, H)
        )(z0)  # (B, H, M)
    return jax.vmap(obs_model)(z_latent)


def windowed_forecast_metrics(
    model,
    eval_data: Union[np.ndarray, jnp.ndarray],
    config: Union[DictConfig, dict],
    forecast_horizon: int,
    n_windows: int,
    warmup_steps: Optional[int] = None,
    stride: Optional[int] = None,
    eval_externals: Optional[Union[np.ndarray, jnp.ndarray]] = None,
    window_batch_size: Optional[int] = None,
) -> dict:
    """Compute windowed forecast RMSE.

    Slides n_windows non-overlapping (or strided) windows over eval_data.  Each
    window uses warmup_steps context steps followed by forecast_horizon target
    steps.

    Args:
        model: Loaded model (Sequential for SSM, tuple/bare rnn for GTF).
        eval_data: Evaluation trajectory of shape (T, obs_dim).
        config: Full training config.
        forecast_horizon: H — number of forecast steps.
        n_windows: Number of windows to average over.
        warmup_steps: Override context length W. If None, read from config:
            - ssm_parallel  → config.training.warmup_steps
            - gtf / gtf_deer → config.training.eval_warmup_steps if > 0,
                               else config.training.gtf.warmup_steps
            When the resolved W is 0, GTF models start each window from
            ``obs_model.inverse_map`` of the first target observation
            (matching ``get_gtf_eval_predictions``); ssm_parallel models
            generate from their default initial state (zeros).
        stride: Gap between consecutive window starts. If None, computed to
            space windows evenly across eval_data.
        window_batch_size: Max windows forecast in one batched solve. If None,
            all windows are solved at once (memory scales with n_windows * W).

    Returns:
        Dict with:
            "rmse":         jnp.ndarray (H,) — RMSE at each forecast horizon.
            "window_rmses": np.ndarray (n_windows,) — RMSE of each window.
            "rmse_mean":    float — mean over windows of each window's RMSE.
                            A window RMSE is the square root of the mean squared
                            error over forecast steps and observed dimensions.
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)

    eval_data = jnp.asarray(eval_data)
    T, obs_dim = eval_data.shape
    H = forecast_horizon

    # Resolve context length W
    if warmup_steps is not None:
        W = warmup_steps
    else:
        W = resolve_warmup_steps(config, for_eval=True)

    if W < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {W}.")

    window_len = W + H
    if window_len > T:
        raise ValueError(
            f"window_len (warmup {W} + horizon {H} = {window_len}) exceeds eval_data length {T}."
        )

    max_start = T - window_len
    if n_windows > max_start + 1:
        raise ValueError(
            f"Cannot fit {n_windows} windows in eval_data of length {T} "
            f"with window_len={window_len}."
        )

    if stride is None:
        stride = max(1, max_start // (n_windows - 1)) if n_windows > 1 else 0

    starts = jnp.asarray([i * stride for i in range(n_windows)])

    # Build stacked (B, W, obs_dim) warmup and (B, H, obs_dim) target batches.
    # When W=0, warmup_batch has shape (B, 0, obs_dim). GTF derives z0 from
    # the first target point; SSM uses its default autonomous initial state.
    warmup_batch = jax.vmap(
        lambda s: jax.lax.dynamic_slice_in_dim(eval_data, s, W, axis=0)
    )(starts)
    target_batch = jax.vmap(
        lambda s: jax.lax.dynamic_slice_in_dim(eval_data, s + W, H, axis=0)
    )(starts)
    target_start = target_batch[:, 0]  # (B, obs_dim); used for GTF seeding/alignment.

    s_warmup_batch = None
    s_target_batch = None
    if eval_externals is not None:
        ext_jax = jnp.asarray(eval_externals)
        if ext_jax.ndim != 2:
            raise ValueError(
                "eval_externals must have shape (time, externals_dim). "
                f"Got {tuple(ext_jax.shape)}."
            )
        if ext_jax.shape[0] != T:
            raise ValueError(
                f"eval_externals time length {ext_jax.shape[0]} must match eval_data length {T}."
            )
        s_warmup_batch = jax.vmap(
            lambda s: jax.lax.dynamic_slice_in_dim(ext_jax, s, W, axis=0)
        )(starts)
        s_target_batch = jax.vmap(
            lambda s: jax.lax.dynamic_slice_in_dim(ext_jax, s + W, H, axis=0)
        )(starts)

    chunk = n_windows if window_batch_size is None else max(1, window_batch_size)
    y_pred_chunks = []
    for lo in range(0, n_windows, chunk):
        hi = min(lo + chunk, n_windows)
        y_pred_chunks.append(
            _batched_forecast_from_warmup(
                model,
                config,
                warmup_batch[lo:hi],
                H,
                target_start=target_start[lo:hi],
                s_warmup_batch=None if s_warmup_batch is None else s_warmup_batch[lo:hi],
                s_target_batch=None if s_target_batch is None else s_target_batch[lo:hi],
            )
        )
    y_pred = jnp.concatenate(y_pred_chunks, axis=0)
    sq_err = (y_pred - target_batch) ** 2  # (B, H, obs_dim)

    # True RMSE for each window, pooled over horizons and observed dimensions.
    window_rmses = jnp.sqrt(jnp.mean(sq_err, axis=(1, 2)))  # (B,)

    # Raw RMSE per horizon: mean over windows and obs_dim, then sqrt
    rmse = jnp.sqrt(jnp.mean(sq_err, axis=(0, 2)))  # (H,)

    window_rmses_np = np.asarray(window_rmses)

    return {
        "rmse": rmse,
        "window_rmses": window_rmses_np,  # (n_windows,)
        "rmse_mean": float(np.mean(window_rmses_np)),
    }
