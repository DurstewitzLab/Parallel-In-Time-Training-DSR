"""Observation model implementations."""

from math import sqrt
from typing import Optional

import jax
import jax.nn as jnn
import jax.numpy as jnp

from .base import ObservationModel


def _svd_semi_orthogonal(
    key: jax.random.PRNGKey,
    obs_dim: int,
    n_cols: int,
) -> jnp.ndarray:
    """Random Gaussian map with unit nonzero singular values, shape (obs_dim, n_cols)."""
    U, _, Vt = jnp.linalg.svd(jax.random.normal(key, (obs_dim, n_cols)))
    return U @ jnp.eye(obs_dim, n_cols) @ Vt


def _init_linear_map(
    key: jax.random.PRNGKey,
    obs_dim: int,
    latent_dim: int,
    slow_init: bool,
) -> jnp.ndarray:
    """Initialize an observation map with unit nonzero singular values.

    Slow initialization uses an identity embedding only when the latent state
    can represent every observation coordinate directly. When ``latent_dim <
    obs_dim``, use the standard random semi-orthogonal map instead of selecting
    only the first ``latent_dim`` observation coordinates.
    """
    if slow_init and latent_dim >= obs_dim:
        return jnp.eye(obs_dim, latent_dim)

    return _svd_semi_orthogonal(key, obs_dim, latent_dim)


class LinearObs(ObservationModel):
    """Linear observation model x = Bz with pseudoinverse for forcing.

    B is initialized via SVD of a random matrix for near-orthogonality,
    or as [I_{obs_dim} | 0] when slow_init=True and latent_dim >= obs_dim.
    Slow initialization falls back to the SVD initialization when latent_dim
    < obs_dim.
    """

    B: jnp.ndarray

    def __init__(
        self,
        key: jax.random.PRNGKey,
        obs_dim: int,
        latent_dim: int,
        slow_init: bool = False,
    ):
        self.B = _init_linear_map(key, obs_dim, latent_dim, slow_init)

    def __call__(
        self,
        z: jnp.ndarray,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        return z @ self.B.T

    def inverse(self) -> jnp.ndarray:
        """Pseudoinverse of B, shape (latent_dim, obs_dim)."""
        return jnp.linalg.pinv(self.B)

    def inverse_map(self, x: jnp.ndarray) -> jnp.ndarray:
        """Map observations to latent space via pseudoinverse."""
        return x @ self.inverse().T


class shPLRNNObs(ObservationModel):
    """Shallow PLRNN observation model with two-layer ReLU activation."""

    W1: jnp.ndarray
    W2: jnp.ndarray
    h1: jnp.ndarray

    def __init__(
        self,
        key: jax.random.PRNGKey,
        latent_dim: int,
        obs_dim: int,
        hidden_dim: int,
    ):
        """Initialize shallow PLRNN observation model.

        Args:
            key: PRNG key for initialization
            latent_dim: Dimension of latent state
            obs_dim: Dimension of observations
            hidden_dim: Dimension of hidden layer
        """
        key1, key2 = jax.random.split(key, 2)
        # Both matrices are stored as (out_features, in_features).
        self.W1 = (
            jax.random.normal(key1, (hidden_dim, latent_dim)) * 1 / sqrt(latent_dim)
        )
        self.W2 = jax.random.normal(key2, (obs_dim, hidden_dim)) * 1 / sqrt(hidden_dim)
        self.h1 = jnp.zeros(hidden_dim)

    @jax.jit
    def __call__(
        self,
        z: jnp.ndarray,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Map latent states to observations.

        Args:
            z: Latent states of shape (T, B, latent_dim) or (B, latent_dim) or (T, latent_dim)
            key: Optional PRNG key.

        Returns:
            Observations of same shape as z but with obs_dim in last dimension
        """
        if z.ndim == 3:
            h1_broadcast = jnp.expand_dims(jnp.expand_dims(self.h1, 0), 0)
            z1 = jnp.einsum("tbi,ij->tbj", z, self.W1.T) + h1_broadcast
            z1_relu = jnn.relu(z1)
            return jnp.einsum("tbi,ij->tbj", z1_relu, self.W2.T)
        else:
            z1 = z @ self.W1.T + self.h1
            z1_relu = jnn.relu(z1)
            return z1_relu @ self.W2.T
