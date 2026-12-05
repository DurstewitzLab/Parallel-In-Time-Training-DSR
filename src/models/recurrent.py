"""Recurrent cell implementations."""

from typing import Optional, Tuple

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
from jax import lax

from .base import RecurrentCell


def _uniform_init(key: jax.random.PRNGKey, shape: tuple[int, ...]) -> jnp.ndarray:
    fan_in = shape[-1] if shape[-1] > 0 else 1
    r_hi = 1 / jnp.sqrt(fan_in)
    return jax.random.uniform(key, shape, minval=-r_hi, maxval=r_hi)


def _slow_init_A_and_factor(
    latent_dim: int, target_A: float, use_tanh_A: bool
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return diagonal ``A`` and per-unit input scale for slow-init.

    ``target_A``: scalar (broadcast to every unit) or a length-``latent_dim``
    sequence giving a per-unit initial effective recurrence value.
    """
    target_A_arr = jnp.asarray(target_A)
    if target_A_arr.ndim == 0:
        target_A_arr = jnp.full((latent_dim,), target_A_arr)
    elif target_A_arr.shape != (latent_dim,):
        raise ValueError(
            f"slow_init target_A must be a scalar or a length-{latent_dim} "
            f"vector, got shape {target_A_arr.shape}."
        )
    if use_tanh_A:
        A = jnp.arctanh(target_A_arr)
        A_factor = jnp.sqrt(1 - jnn.tanh(A) ** 2)
    else:
        A = target_A_arr
        A_factor = jnp.sqrt(1 - A**2)
    return A, A_factor


def _full_matrix_init(
    key: jax.random.PRNGKey,
    latent_dim: int,
    target_A: float,
    perturbation_scale: float,
    use_tanh_A: bool,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Initialize a near-identity matrix at a prescribed spectral radius."""
    target_A_arr = jnp.asarray(target_A)
    if target_A_arr.ndim != 0:
        raise ValueError(
            "FullLinearRecurrence target_A must be a scalar, "
            f"got shape {target_A_arr.shape}."
        )
    target_A_value = float(target_A_arr)
    if not 0.0 <= target_A_value <= 1.0:
        raise ValueError(
            "FullLinearRecurrence target_A must be in [0, 1], "
            f"got {target_A_value}."
        )
    if use_tanh_A and target_A_value == 1.0:
        raise ValueError(
            "FullLinearRecurrence target_A must be less than 1 when "
            "use_tanh_A=True."
        )
    if perturbation_scale < 0:
        raise ValueError(
            "FullLinearRecurrence perturbation_scale must be non-negative, "
            f"got {perturbation_scale}."
        )

    noise = perturbation_scale * jax.random.normal(
        key, (latent_dim, latent_dim)
    )
    diagonal = jnp.arange(latent_dim)
    noise = noise.at[diagonal, diagonal].set(0.0)
    A_eff = jnp.eye(latent_dim) + noise
    spectral_radius = jnp.max(jnp.abs(jnp.linalg.eigvals(A_eff)))
    A_eff = target_A_arr * A_eff / spectral_radius

    if use_tanh_A:
        if float(jnp.max(jnp.abs(A_eff))) >= 1.0:
            raise ValueError(
                "The initialized effective A contains entries outside (-1, 1); "
                "reduce perturbation_scale or target_A."
            )
        A = jnp.arctanh(A_eff)
    else:
        A = A_eff
    input_factor = jnp.sqrt(1.0 - target_A_arr**2)
    return A, input_factor


class DiagonalLinearRecurrence(RecurrentCell):
    """Diagonal linear recurrence cell using associative scan.

    Maintains separate parameter matrices for observed inputs (``U``) and
    external inputs (``C``):

        v_t = U @ x_t + C @ s_t + h       (if externals are provided)
        v_t = U @ x_t + h                 (otherwise)
        z_t = A * z_{t-1} + v_t

    When ``externals_dim == 0``, ``C`` is an empty ``(latent_dim, 0)`` array
    and the ``s`` term drops out.
    """

    A: jnp.ndarray
    U: jnp.ndarray
    C: jnp.ndarray
    h: jnp.ndarray
    use_tanh_A: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        key: jax.random.PRNGKey,
        latent_dim: int,
        obs_dim: int,
        externals_dim: int = 0,
        use_tanh_A: bool = False,
        target_A: float = 0.99,
    ):
        """Initialize diagonal linear recurrence cell.

        Args:
            key: PRNG key for initialization
            latent_dim: Dimension of latent state
            obs_dim: Dimension of observations
            externals_dim: Dimension of external inputs (default: 0)
            use_tanh_A: If True, apply tanh to A before the recurrence.
            target_A: Effective diagonal recurrence value for slow initialization.
                Scalar (applied to every unit) or a length-``latent_dim``
                sequence giving a per-unit initial value.
        """
        Ukey, Ckey = jax.random.split(key, 2)
        self.A, A_factor = _slow_init_A_and_factor(latent_dim, target_A, use_tanh_A)
        if use_tanh_A:
            u_factor = jnp.sqrt(1.0 - jnn.tanh(self.A))
        else:
            u_factor = jnp.sqrt(1.0 - self.A)
        self.U = u_factor.reshape(-1, 1) * _uniform_init(
            Ukey, (latent_dim, obs_dim)
        )
        if externals_dim > 0:
            self.C = A_factor.reshape(-1, 1) * _uniform_init(
                Ckey, (latent_dim, externals_dim)
            )
        else:
            self.C = jnp.zeros((latent_dim, 0))
        self.h = jnp.zeros((latent_dim,))
        self.use_tanh_A = use_tanh_A

    def _effective_A(self) -> jnp.ndarray:
        """Return the effective diagonal recurrence (tanh(A) or raw A)."""
        if self.use_tanh_A:
            return jnn.tanh(self.A)
        return self.A

    @eqx.filter_jit
    def __call__(
        self,
        x: jnp.ndarray,
        s: Optional[jnp.ndarray] = None,
        z0: Optional[jnp.ndarray] = None,
        sequential: bool = False,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Forward pass.

        Args:
            x: (T, B, obs_dim) or (T, obs_dim) observed inputs.
            s: Optional (T, B, externals_dim) or (T, externals_dim) external
               inputs aligned with ``x``. When None, the externals term is
               dropped regardless of ``self.C``.
            z0: (B, latent_dim) or (latent_dim,) or None
            sequential: Whether to use sequential scan
            key: Optional PRNG key.

        Returns:
            z: (T, B, latent_dim) or (T, latent_dim)
        """
        if x.ndim == 2:
            x = x[:, None, :]
            if s is not None:
                s = s[:, None, :]
            if z0 is not None and z0.ndim == 1:
                z0 = z0[None, :]
            was_unbatched = True
        else:
            was_unbatched = False

        v = x @ self.U.T + self.h
        if s is not None and self.C.shape[1] > 0:
            v = v + s @ self.C.T
        A = self._effective_A()

        if sequential:
            zs = self._scan(A, v, z0=z0)
        else:
            zs = self._associative_scan(A, v, z0=z0)

        if was_unbatched:
            zs = zs[:, 0, :]

        return zs


    @staticmethod
    @eqx.filter_jit
    def _scan(
        A: jnp.ndarray, v: jnp.ndarray, z0: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Sequential scan implementation."""

        def step(z_prev, v_t):
            z_next = A * z_prev + v_t
            return z_next, z_next

        if z0 is None:
            if v.ndim == 2:
                z0 = jnp.zeros_like(A)
            else:
                z0 = jnp.zeros((v.shape[1], A.shape[0]), dtype=A.dtype)

        _, zs = lax.scan(step, z0, v)
        return zs

    @staticmethod
    @eqx.filter_jit
    def _associative_scan(
        A: jnp.ndarray, v: jnp.ndarray, z0: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Optimized associative scan implementation."""

        def compose_diag_affine(
            left: Tuple[jnp.ndarray, jnp.ndarray],
            right: Tuple[jnp.ndarray, jnp.ndarray],
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            d_left, b_left = left
            d_right, b_right = right
            return d_right * d_left, d_right * b_left + b_right

        T = v.shape[0]
        # Build per-step elementwise affine maps f_t(z) = A_diag * z + x_t
        if v.ndim == 2:
            ds = jnp.broadcast_to(A, (T, A.shape[0]))
            bs = v
            A_prefix, zs = lax.associative_scan(compose_diag_affine, (ds, bs))
            if z0 is not None:
                zs = A_prefix * z0 + zs
        else:
            B = v.shape[1]
            ds = jnp.broadcast_to(A, (T, B, A.shape[0]))
            bs = v
            A_prefix, zs = lax.associative_scan(compose_diag_affine, (ds, bs))
            if z0 is not None:
                zs = A_prefix * z0[None, :, :] + zs

        return zs


class FullLinearRecurrence(RecurrentCell):
    """Full-matrix linear recurrence supporting sequential and parallel scans.

    The recurrence is

        z_t = A_eff @ z_{t-1} + U @ x_t + C @ s_t + h,

    where ``A_eff`` is initialized from a perturbed identity and normalized to
    have spectral radius ``target_A``.
    """

    A: jnp.ndarray
    U: jnp.ndarray
    C: jnp.ndarray
    h: jnp.ndarray
    use_tanh_A: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        key: jax.random.PRNGKey,
        latent_dim: int,
        obs_dim: int,
        externals_dim: int = 0,
        use_tanh_A: bool = False,
        target_A: float = 0.99,
        perturbation_scale: float = 0.01,
    ):
        """Initialize a full linear recurrence close to the identity."""
        Akey, Ukey, Ckey = jax.random.split(key, 3)
        self.A, input_factor = _full_matrix_init(
            Akey,
            latent_dim,
            target_A,
            perturbation_scale,
            use_tanh_A,
        )
        self.U = input_factor * _uniform_init(Ukey, (latent_dim, obs_dim))
        if externals_dim > 0:
            self.C = input_factor * _uniform_init(
                Ckey, (latent_dim, externals_dim)
            )
        else:
            self.C = jnp.zeros((latent_dim, 0))
        self.h = jnp.zeros((latent_dim,))
        self.use_tanh_A = use_tanh_A

    def _effective_A(self) -> jnp.ndarray:
        """Return the effective full recurrence matrix."""
        if self.use_tanh_A:
            return jnn.tanh(self.A)
        return self.A

    @eqx.filter_jit
    def __call__(
        self,
        x: jnp.ndarray,
        s: Optional[jnp.ndarray] = None,
        z0: Optional[jnp.ndarray] = None,
        sequential: bool = False,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Apply the recurrence to a batched or unbatched input sequence."""
        if x.ndim == 2:
            x = x[:, None, :]
            if s is not None:
                s = s[:, None, :]
            if z0 is not None and z0.ndim == 1:
                z0 = z0[None, :]
            was_unbatched = True
        else:
            was_unbatched = False

        v = x @ self.U.T + self.h
        if s is not None and self.C.shape[1] > 0:
            v = v + s @ self.C.T
        A = self._effective_A()

        if sequential:
            zs = self._scan(A, v, z0=z0)
        else:
            zs = self._associative_scan(A, v, z0=z0)

        if was_unbatched:
            zs = zs[:, 0, :]
        return zs

    @staticmethod
    @eqx.filter_jit
    def _scan(
        A: jnp.ndarray, v: jnp.ndarray, z0: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Sequential full-matrix scan."""

        def step(z_prev, v_t):
            z_next = z_prev @ A.T + v_t
            return z_next, z_next

        if z0 is None:
            z0 = jnp.zeros(v.shape[1:], dtype=A.dtype)
        _, zs = lax.scan(step, z0, v)
        return zs

    @staticmethod
    @eqx.filter_jit
    def _associative_scan(
        A: jnp.ndarray, v: jnp.ndarray, z0: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Parallel scan over full affine maps."""

        def compose_affine(
            left: Tuple[jnp.ndarray, jnp.ndarray],
            right: Tuple[jnp.ndarray, jnp.ndarray],
        ) -> Tuple[jnp.ndarray, jnp.ndarray]:
            A_left, b_left = left
            A_right, b_right = right
            return A_right @ A_left, A_right @ b_left + b_right

        T, B, latent_dim = v.shape
        As = jnp.broadcast_to(A, (T, B, latent_dim, latent_dim))
        bs = v[..., None]
        A_prefix, zs = lax.associative_scan(compose_affine, (As, bs))
        if z0 is not None:
            zs = A_prefix @ z0[None, :, :, None] + zs
        return zs[..., 0]


class GainNormalizedDiagonalLinearRecurrence(DiagonalLinearRecurrence):
    """Diagonal recurrence with bounded steady-state input and bias gains.

    The update is

        z_t = A_eff * z_{t-1} + (1 - A_eff) * (U @ x_t + C @ s_t + h)

    so constant inputs have unit DC gain independently of how close ``A_eff``
    is to one. ``U``, ``C``, and ``h`` are stored as the unscaled parameters.
    """

    def __init__(
        self,
        key: jax.random.PRNGKey,
        latent_dim: int,
        obs_dim: int,
        externals_dim: int = 0,
        use_tanh_A: bool = False,
        target_A: float = 0.99,
    ):
        Ukey, Ckey = jax.random.split(key, 2)
        self.A, _ = _slow_init_A_and_factor(latent_dim, target_A, use_tanh_A)
        self.U = _uniform_init(Ukey, (latent_dim, obs_dim))
        if externals_dim > 0:
            self.C = _uniform_init(Ckey, (latent_dim, externals_dim))
        else:
            self.C = jnp.zeros((latent_dim, 0))
        self.h = jnp.zeros((latent_dim,))
        self.use_tanh_A = use_tanh_A

    def effective_input_parameters(
        self,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Return input, externals, and bias parameters used by the update."""
        gain = 1.0 - self._effective_A()
        return (
            gain[:, None] * self.U,
            gain[:, None] * self.C,
            gain * self.h,
        )

    @eqx.filter_jit
    def __call__(
        self,
        x: jnp.ndarray,
        s: Optional[jnp.ndarray] = None,
        z0: Optional[jnp.ndarray] = None,
        sequential: bool = False,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        if x.ndim == 2:
            x = x[:, None, :]
            if s is not None:
                s = s[:, None, :]
            if z0 is not None and z0.ndim == 1:
                z0 = z0[None, :]
            was_unbatched = True
        else:
            was_unbatched = False

        A = self._effective_A()
        U_eff, C_eff, h_eff = self.effective_input_parameters()
        v = x @ U_eff.T + h_eff
        if s is not None and C_eff.shape[1] > 0:
            v = v + s @ C_eff.T

        if sequential:
            zs = self._scan(A, v, z0=z0)
        else:
            zs = self._associative_scan(A, v, z0=z0)

        if was_unbatched:
            zs = zs[:, 0, :]
        return zs
