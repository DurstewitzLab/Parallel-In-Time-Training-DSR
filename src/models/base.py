"""Base classes for recurrent cells and observation models."""

from abc import ABC, abstractmethod
from typing import Optional

import equinox as eqx
import jax
import jax.numpy as jnp


class RecurrentCell(eqx.Module, ABC):
    """Base class for recurrent cells."""

    @abstractmethod
    def __call__(
        self,
        x: jnp.ndarray,
        s: Optional[jnp.ndarray] = None,
        z0: Optional[jnp.ndarray] = None,
        sequential: bool = False,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Forward pass through the recurrent cell.

        Args:
            x: Input sequence of shape (T, obs_dim) or (T, B, obs_dim)
            s: Optional external inputs aligned with ``x``
            z0: Initial state of shape (latent_dim,), (B, latent_dim) or None
            sequential: Whether to use sequential scan (slower but more memory efficient)
            key: Optional PRNG key

        Returns:
            Hidden states of shape (T, latent_dim) or (T, B, latent_dim)
        """
        pass


class ObservationModel(eqx.Module, ABC):
    """Base class for observation models."""

    @abstractmethod
    def __call__(
        self,
        z: jnp.ndarray,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Map latent states to observations.

        Args:
            z: Latent states of shape (T, B, latent_dim) or (B, latent_dim)
            key: Optional PRNG key

        Returns:
            Observations of shape (T, B, obs_dim) or (B, obs_dim)
        """
        pass
