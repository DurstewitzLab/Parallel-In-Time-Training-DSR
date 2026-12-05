"""Jacobian spectrum diagnostics along DEER-solved orbits.

Utilities to compute the singular-value drop-off of cumulative Jacobian products
along a GTF-DEER solved eval trajectory. Used as an optional TensorBoard
diagnostic during GTF-DEER training.
"""

from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from ..solvers.gtf import gtf_deer_solve
from ..training.helpers import (
    obs_forcing_kwargs,
    unpack_gtf_model,
)


@jax.jit
def cumulative_jacobian_product(Js: jnp.ndarray) -> jnp.ndarray:
    """Left-to-right cumulative product of Jacobians.

    out[t] = Js[t] @ Js[t-1] @ ... @ Js[0].
    """
    return jax.lax.associative_scan(lambda a, b: b @ a, Js, axis=0)


@eqx.filter_jit
def _spectrum_linear_obs_forcing(rnn, traj, alpha, B_pinv, obs_B, inputs, deer_kw):
    Z_inf, _ = gtf_deer_solve(
        rnn,
        traj,
        obs_B=obs_B,
        B_pinv=B_pinv,
        alpha=alpha,
        inputs=inputs,
        **deer_kw,
    )
    Z_inf = jax.lax.stop_gradient(Z_inf)  # z_1 .. z_T
    proj = traj @ B_pinv.T
    # States fed into each step: z_0 (first projected observation) .. z_{T-1}.
    Z_prev = jnp.concatenate([proj[:1], Z_inf[:-1]], axis=0)
    M = rnn.A.shape[0]
    P = jnp.eye(M, dtype=Z_prev.dtype) - alpha * (B_pinv @ obs_B)
    # Bare: Jacobian of the autonomous map along the orbit.
    Js_bare = jax.vmap(rnn.jacobian)(Z_prev)
    # Effective: Jacobian of the forced map z -> F(P z + alpha * proj_t),
    # i.e. J_F(P z_t + alpha * proj_t) @ P (as used by the DEER solver).
    forced_inputs = Z_prev @ P.T + alpha * proj[:-1]
    Js_eff = jax.vmap(rnn.jacobian)(forced_inputs) @ P
    sv_bare = jax.vmap(jnp.linalg.svdvals)(cumulative_jacobian_product(Js_bare))
    sv_eff = jax.vmap(jnp.linalg.svdvals)(cumulative_jacobian_product(Js_eff))
    return sv_bare, sv_eff


def jacobian_spectrum_on_trajectory(
    model,
    eval_trajectory: jnp.ndarray,
    alpha: float,
    max_length: Optional[int] = None,
    externals: Optional[jnp.ndarray] = None,
    deer_kwargs: Optional[dict] = None,
):
    """Compute (sv_bare, sv_effective) along a GTF-DEER solved orbit.

    Args:
        model: ``(rnn, LinearObs)`` GTF/DEER model tuple.
        eval_trajectory: Observations of shape (T, N).
        alpha: Forcing strength used in gtf_deer_solve.
        max_length: Optional cap on T (uses the head of the trajectory).
        externals: Optional external inputs aligned with ``eval_trajectory``.
        deer_kwargs: DEER solver settings (see
            ``evaluation.predictions.deer_solve_kwargs_from_config``).

    Returns:
        Dict with keys 'sv_bare', 'sv_effective' (both (T-1, M)) and 'alpha'.
    """
    traj = jnp.asarray(eval_trajectory)
    if max_length is not None and traj.shape[0] > max_length:
        traj = traj[:max_length]
    inputs = None
    if externals is not None:
        # One input per transition: externals for steps 0 .. T-2.
        inputs = jnp.asarray(externals)[: traj.shape[0] - 1]
    alpha_arr = jnp.asarray(alpha, dtype=float)
    rnn, obs_model = unpack_gtf_model(model)
    obs_kw = obs_forcing_kwargs(obs_model)
    B_pinv = obs_kw["B_pinv"]
    obs_B = obs_kw["obs_B"]
    deer_kw = dict(deer_kwargs or {})
    deer_kw.setdefault("targets_as_init", True)
    sv_bare, sv_eff = _spectrum_linear_obs_forcing(
        rnn, traj, alpha_arr, B_pinv, obs_B, inputs, deer_kw
    )
    return {
        "sv_bare": sv_bare,
        "sv_effective": sv_eff,
        "alpha": float(alpha_arr),
    }


def plot_sv_dropoff(svdvals: np.ndarray, title: str) -> plt.Figure:
    """Line plot of all M singular-value curves vs time.

    Log y-scale with reference lines at 1 and machine epsilon.
    """
    sv = np.asarray(svdvals)
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    ax.plot(sv, linewidth=0.8)
    ax.axhline(1.0, color="k", linestyle="--", linewidth=1.0)
    eps = float(np.finfo(sv.dtype).eps)
    ax.axhline(eps, color="r", linestyle=":", linewidth=1.0, label="machine epsilon")
    ax.set_xlabel("Time step")
    ax.set_ylabel("Singular values")
    ax.set_yscale("log")
    finite = sv[np.isfinite(sv)]
    top = float(finite.max()) if finite.size else 1.0
    ax.set_ylim(bottom=eps, top=max(top, 1.0) * 1.1)
    ax.set_title(title)
    ax.legend(loc="lower left", fontsize=8)
    return fig
