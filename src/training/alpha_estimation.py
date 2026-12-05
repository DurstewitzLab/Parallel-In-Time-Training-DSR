"""Jacobian-based alpha estimation for adaptive generalized teacher forcing."""

import equinox as eqx
import jax
import jax.numpy as jnp


_DEFAULT_POWER_ITERS = 10
ALPHA_ESTIMATION_METHODS = frozenset(
    {"batch_maximum", "product_upper_bound", "arithmetic_mean", "constant"}
)


def opt_alpha(spectral_norm: jnp.ndarray, min_norm: float = 1e-12) -> jnp.ndarray:
    """Return ``max(0, 1 - 1 / spectral_norm)``."""
    norm = jnp.maximum(jnp.asarray(spectral_norm), min_norm)
    return jnp.maximum(0.0, 1.0 - 1.0 / norm)


def smooth_adaptive_alpha(current: float, estimate: float, gamma: float) -> float:
    """Apply the reference update: jump upward, exponentially smooth downward."""
    gamma = float(gamma)
    if not 0.0 <= gamma <= 1.0:
        raise ValueError(f"alpha_gamma must be in [0, 1], got {gamma}.")
    current = float(current)
    estimate = float(estimate)
    if estimate > current:
        return estimate
    return gamma * current + (1.0 - gamma) * estimate


def _spectral_norm_power(
    jacobian: jnp.ndarray, n_iters: int = _DEFAULT_POWER_ITERS
) -> jnp.ndarray:
    """Estimate the largest singular value by power iteration on J.T @ J."""
    dim = jacobian.shape[0]
    vector = jnp.ones(dim, dtype=jacobian.dtype) / jnp.sqrt(
        jnp.asarray(dim, dtype=jacobian.dtype)
    )

    def body(_, value):
        value = jacobian.T @ (jacobian @ value)
        return value / jnp.maximum(jnp.linalg.norm(value), 1e-30)

    vector = jax.lax.fori_loop(0, n_iters, body, vector)
    return jnp.linalg.norm(jacobian @ vector)


def _spectral_norm_eigh(jacobian: jnp.ndarray) -> jnp.ndarray:
    largest_eigenvalue = jnp.linalg.eigvalsh(jacobian.T @ jacobian)[-1]
    return jnp.sqrt(jnp.maximum(largest_eigenvalue, 0.0))


def _compute_spectral_norms(jacobians: jnp.ndarray) -> jnp.ndarray:
    """Map Jacobians of shape (B, T, M, M) to norms of shape (B, T)."""
    shape = jacobians.shape
    flat = jacobians.reshape(-1, shape[-2], shape[-1])
    norms = jax.vmap(_spectral_norm_eigh)(flat)
    return norms.reshape(shape[0], shape[1])


@eqx.filter_jit
def _estimate_alpha_jitted(
    model,
    states: jnp.ndarray,
    *,
    method: str,
    min_norm: float,
    n_iters: int,
) -> jnp.ndarray:
    batch_size, time_steps, latent_dim = states.shape
    states_flat = states.reshape(batch_size * time_steps, latent_dim)
    jacobians = jax.vmap(model.jacobian)(states_flat)
    jacobians = jacobians.reshape(batch_size, time_steps, latent_dim, latent_dim)

    if method == "batch_maximum":
        spectral_norm = _compute_spectral_norms(jacobians).max()
    elif method == "product_upper_bound":
        norms = _compute_spectral_norms(jacobians)
        per_batch = jnp.exp(jnp.mean(jnp.log(jnp.maximum(norms, 1e-30)), axis=1))
        spectral_norm = per_batch.max()
    elif method == "arithmetic_mean":
        mean_jacobians = jnp.mean(jacobians, axis=1)
        per_batch = jax.vmap(
            lambda value: _spectral_norm_power(value, n_iters=n_iters)
        )(mean_jacobians)
        spectral_norm = per_batch.max()
    else:
        raise ValueError(f"Unknown alpha estimation method: {method!r}.")

    return opt_alpha(spectral_norm, min_norm=min_norm)


def compute_alpha_from_states(
    model,
    states: jnp.ndarray,
    method: str = "batch_maximum",
    min_norm: float = 1e-12,
    subsample_t: int = 1,
    n_iters: int = _DEFAULT_POWER_ITERS,
) -> jnp.ndarray:
    """Estimate alpha from model Jacobians evaluated along latent trajectories."""
    if not hasattr(model, "jacobian"):
        raise ValueError(
            "Adaptive alpha requires a model with jacobian(z) (e.g. shPLRNN)."
        )
    if method not in ALPHA_ESTIMATION_METHODS - {"constant"}:
        raise ValueError(
            f"Unknown alpha estimation method: {method!r}; expected one of "
            f"{sorted(ALPHA_ESTIMATION_METHODS - {'constant'})}."
        )
    if states.ndim != 3 or states.shape[0] == 0 or states.shape[1] == 0:
        raise ValueError(
            "states must have non-empty shape (batch, time, latent_dim), "
            f"got {states.shape}."
        )
    subsample_t = int(subsample_t)
    if subsample_t < 1:
        raise ValueError(f"alpha_estimation_subsample must be >= 1, got {subsample_t}.")
    n_iters = int(n_iters)
    if n_iters < 1:
        raise ValueError(f"n_iters must be >= 1, got {n_iters}.")

    states = states[:, ::subsample_t, :]
    return _estimate_alpha_jitted(
        model,
        states,
        method=method,
        min_norm=float(min_norm),
        n_iters=n_iters,
    )
