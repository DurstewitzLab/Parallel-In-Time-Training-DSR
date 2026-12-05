"""Time series dataset for training."""

from functools import partial
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from jax.random import PRNGKey


class TimeSeriesDataset:
    """
    A fully on-device, JIT-compatible sampler that returns one observation trajectory
    ``seq`` per batch item of length ``sequence_length + 1`` (consecutive time
    samples). Callers split ``x, y = seq[..., :-1, :], seq[..., 1:, :]`` when they
    need aligned inputs and one-step-ahead targets.

    Optionally samples aligned external inputs as ``s_seq`` with the same time
    length as ``seq``; use ``s_seq[..., :-1, :]`` to align with ``x``.
    """

    def __init__(
        self,
        data: jnp.ndarray,
        batch_size: int,
        sequence_length: int,
        noise_std: float = 0.0,
        externals: Optional[jnp.ndarray] = None,
    ):
        """Initialize time series dataset.

        Args:
            data: Time series data of shape (T_full, n_features) or
                (n_traj, T_full, n_features).
            batch_size: Number of sequences per batch
            sequence_length: Length of each sequence
            noise_std: Std of Gaussian noise added to sampled batches (0 = disabled).
                Only applied to ``data``; external inputs are never noised.
            externals: Optional external input array with matching leading shape
                as ``data`` and last-axis size ``externals_dim``. When provided,
                ``sample_batch`` returns ``(seq, s_seq, traj_indices, start_indices)``
                with the same time length per window (``sequence_length + 1``).
        """
        if data.ndim == 2:
            self.data = data[None, ...]
        elif data.ndim == 3:
            self.data = data
        else:
            raise ValueError(
                f"data must be 2D or 3D, got shape {data.shape} with ndim={data.ndim}."
            )
        self.batch_size = batch_size
        self.sequence_length = sequence_length
        self.noise_std = noise_std
        self.n_traj, self.t_full, self.n_features = self.data.shape

        if self.t_full < self.sequence_length + 1:
            raise ValueError(
                f"Data length ({self.t_full}) must be at least sequence_length + 1 ({self.sequence_length + 1})."
            )

        self.num_sequences = self.t_full - self.sequence_length
        self.num_windows = self.n_traj * self.num_sequences

        if externals is not None:
            ext = externals
            if ext.ndim == 2:
                ext = ext[None, ...]
            elif ext.ndim != 3:
                raise ValueError(
                    f"externals must be 2D or 3D, got shape {ext.shape} with ndim={ext.ndim}."
                )
            if ext.shape[:-1] != self.data.shape[:-1]:
                raise ValueError(
                    f"externals leading shape {ext.shape[:-1]} must match data leading shape {self.data.shape[:-1]}."
                )
            self.externals = ext
            self.externals_dim = ext.shape[-1]
        else:
            self.externals = None
            self.externals_dim = 0

        def _slicer(array, traj_index, start_index, feat_dim):
            return jax.lax.dynamic_slice(
                array,
                (traj_index, start_index, 0),
                (1, self.sequence_length + 1, feat_dim),
            )

        self._batched_data_slicer = jax.vmap(
            partial(_slicer, feat_dim=self.n_features), in_axes=(None, 0, 0)
        )
        if self.externals is not None:
            self._batched_externals_slicer = jax.vmap(
                partial(_slicer, feat_dim=self.externals_dim),
                in_axes=(None, 0, 0),
            )
        else:
            self._batched_externals_slicer = None

    @partial(jax.jit, static_argnums=(0,))
    def sample_batch(
        self, key: PRNGKey
    ) -> Tuple[PRNGKey, Tuple[jnp.ndarray, ...]]:
        """Samples a random batch of contiguous observation windows.

        Args:
            key: PRNG key for sampling

        Returns:
            Tuple of (new_key, batch) where ``batch`` is:
            - ``(seq, traj_indices, start_indices)`` with ``seq`` of shape
              ``(batch_size, sequence_length + 1, n_features)`` and index arrays
              of shape ``(batch_size,)``.
            - ``(seq, s_seq, traj_indices, start_indices)`` when externals are
              configured, with ``s_seq`` of shape
              ``(batch_size, sequence_length + 1, externals_dim)``.
        """
        key_for_sampling, new_key = jax.random.split(key)
        batch_indices = jax.random.randint(
            key_for_sampling,
            shape=(self.batch_size,),
            minval=0,
            maxval=self.num_windows,
        )
        traj_indices = batch_indices // self.num_sequences
        start_indices = batch_indices % self.num_sequences

        data_windows = self._batched_data_slicer(
            self.data, traj_indices, start_indices
        )
        data_windows = jnp.squeeze(data_windows, axis=1)
        if self.noise_std > 0:
            key_noise, new_key = jax.random.split(new_key)
            data_windows = data_windows + self.noise_std * jax.random.normal(
                key_noise, data_windows.shape
            )
        if self.externals is None:
            return new_key, (data_windows, traj_indices, start_indices)

        ext_windows = self._batched_externals_slicer(
            self.externals, traj_indices, start_indices
        )
        ext_windows = jnp.squeeze(ext_windows, axis=1)
        return new_key, (data_windows, ext_windows, traj_indices, start_indices)
