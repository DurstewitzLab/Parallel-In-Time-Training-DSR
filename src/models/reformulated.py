"""Reformulated model classes for autonomous generation."""

from typing import Optional

import equinox as eqx
import jax
import jax.nn as jnn
import jax.numpy as jnp
from jax import lax

from .obs import shPLRNNObs
from .recurrent import DiagonalLinearRecurrence, FullLinearRecurrence


def _uniform_init(key, shape):
    fan_in = shape[-1] if shape[-1] > 0 else 1
    r_hi = 1 / jnp.sqrt(fan_in)
    r_lo = -r_hi
    return jax.random.uniform(key, shape, minval=r_lo, maxval=r_hi)


def _slow_init_A_and_factor(
    fiber_dim: int, base_dim: int, target_A: float, use_tanh_A: bool
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Return diagonal ``A`` and per-unit feedforward scale for slow_init.

    ``target_A``: scalar (broadcast to every unit), a 2-element
    ``[fiber_value, base_value]`` sequence (broadcast to the ``fiber_dim``
    and ``base_dim`` groups respectively), or a length-``fiber_dim +
    base_dim`` sequence giving a per-unit initial effective recurrence
    value.
    """
    latent_dim = fiber_dim + base_dim
    target_A_arr = jnp.asarray(target_A)
    if target_A_arr.ndim == 0:
        target_A_arr = jnp.full((latent_dim,), target_A_arr)
    elif target_A_arr.shape == (2,) and latent_dim != 2:
        target_A_arr = jnp.concatenate(
            [
                jnp.full((fiber_dim,), target_A_arr[0]),
                jnp.full((base_dim,), target_A_arr[1]),
            ]
        )
    elif target_A_arr.shape != (latent_dim,):
        raise ValueError(
            "slow_init target_A must be a scalar, a 2-element "
            "[fiber_value, base_value] sequence, or a length-"
            f"{latent_dim} vector, got shape {target_A_arr.shape}."
        )
    if use_tanh_A:
        A = jnp.arctanh(target_A_arr)
        A_factor = jnp.sqrt(1 - jnn.tanh(A) ** 2)
    else:
        A = target_A_arr
        A_factor = jnp.sqrt(1 - A**2)
    return A, A_factor


def _slow_init_C(
    key: jax.random.PRNGKey,
    latent_dim: int,
    externals_dim: int,
    A_factor: jnp.ndarray,
) -> jnp.ndarray:
    if externals_dim == 0:
        return jnp.zeros((latent_dim, 0))
    return A_factor.reshape(-1, 1) * _uniform_init(key, (latent_dim, externals_dim))


def _init_C(key, latent_dim: int, externals_dim: int, A, use_tanh_A: bool):
    """Initialize the externals matrix ``C`` with the row scaling of ``random_init``'s ``W2``.

    With tanh-A, rows are scaled by ``1 - A_eff``; otherwise ``C`` is unscaled.
    """
    if externals_dim == 0:
        return jnp.zeros((latent_dim, 0))
    base = _uniform_init(key, (latent_dim, externals_dim))
    if use_tanh_A:
        scale = (1 - jnn.tanh(A)).reshape(-1, 1)
        return scale * base
    return base


def _validate_w2_rank(w2_rank: int, latent_dim: int, hidden_dim: int) -> int:
    """Validate and normalize a low-rank W2 rank."""
    w2_rank = int(w2_rank)
    max_rank = min(int(latent_dim), int(hidden_dim))
    if w2_rank < 1 or w2_rank > max_rank:
        raise ValueError(
            f"w2_rank must be in [1, {max_rank}] for latent_dim={latent_dim}, "
            f"hidden_dim={hidden_dim}; got {w2_rank}."
        )
    return w2_rank


def _low_rank_w2_init(key, rows: int, hidden_dim: int, w2_rank: int):
    """Initialize factors with approximately dense W2 entry variance.

    Both factors use the same uniform draw and share the ``3**0.25`` scale so
    that ``(c L) @ (c R)`` matches dense ``W2`` init variance (``c**2 = sqrt(3)``).
    """
    left_key, right_key = jax.random.split(key)
    w2_scale = 3.0**0.25
    W2_left = w2_scale * _uniform_init(left_key, (rows, w2_rank))
    W2_right = w2_scale * _uniform_init(right_key, (w2_rank, hidden_dim))
    return W2_left, W2_right


def _apply_low_rank_w2_latent_scale(
    W2_left: jnp.ndarray, W2_right: jnp.ndarray, row_scale: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Scale the rows of the effective ``W2 = W2_left @ W2_right`` by ``row_scale``.

    Matches the dense ``W2`` row scaling exactly (``diag(a) (L R) =
    (diag(a) L) R``) for scalar and per-unit scales. To keep both factors of
    similar size, ``W2_left`` rows get ``a_i / g`` and ``W2_right`` gets ``g``,
    with ``g = sqrt(mean(a))``. For a scalar scale this is ``sqrt(a)`` on each
    factor.
    """
    row_scale = jnp.asarray(row_scale)
    g = jnp.sqrt(jnp.mean(row_scale))
    W2_left = W2_left * (row_scale / g).reshape(-1, 1)
    W2_right = W2_right * g
    return W2_left, W2_right


def _generate_with_optional_noise(
    model_step,
    T: int,
    latent_dim: int,
    z0: Optional[jnp.ndarray] = None,
    s: Optional[jnp.ndarray] = None,
    process_noise_std: float = 0.0,
    key: Optional[jax.Array] = None,
) -> jnp.ndarray:
    """Roll out ``model_step`` for ``T`` steps with optional additive latent noise."""
    if process_noise_std < 0:
        raise ValueError(
            f"process_noise_std must be non-negative, got {process_noise_std}."
        )
    if z0 is None:
        z0 = jnp.zeros((latent_dim,))

    if s is not None and s.shape[0] != T:
        raise ValueError(
            f"External input length ({s.shape[0]}) must match T ({T})."
        )

    if process_noise_std > 0:
        if key is None:
            raise ValueError(
                "generate requires a PRNG `key` when process_noise_std > 0."
            )
        noise_scale = jnp.asarray(process_noise_std, dtype=z0.dtype)
        eps = noise_scale * jax.random.normal(
            key, (T, latent_dim), dtype=z0.dtype
        )
        if s is None:
            def step_noisy(z_prev, eps_t):
                z_next = model_step(z_prev) + eps_t
                return z_next, z_next

            _, zs = lax.scan(step_noisy, init=z0, xs=eps)
        else:
            def step_ext_noisy(z_prev, inputs_t):
                s_t, eps_t = inputs_t
                z_next = model_step(z_prev, s_t) + eps_t
                return z_next, z_next

            _, zs = lax.scan(step_ext_noisy, init=z0, xs=(s, eps))
        return zs

    if s is None:
        def step(z_prev, _):
            z_next = model_step(z_prev)
            return z_next, z_next

        _, zs = lax.scan(step, init=z0, length=T)
    else:
        def step_ext(z_prev, s_t):
            z_next = model_step(z_prev, s_t)
            return z_next, z_next

        _, zs = lax.scan(step_ext, init=z0, xs=s)
    return zs


class shPLRNN(eqx.Module):
    """Reformulated shallow PLRNN model for autonomous generation.

    Step function (with optional external input ``s``):
        z_next = recurrence(A_eff, z)
                 + W2 @ relu(W1 @ z + h1) + h2 + C @ s

    Here ``recurrence(A_eff, z)`` is ``A_eff * z`` for a diagonal vector and
    ``A_eff @ z`` for a full recurrence matrix.

    When created via from_ssm, W2 = U @ B (the reformulated weight) and
    C is copied from the recurrent cell.
    """

    A: jnp.ndarray
    W1: jnp.ndarray
    h1: jnp.ndarray
    W2: jnp.ndarray
    h2: jnp.ndarray
    C: jnp.ndarray
    use_tanh_A: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        A: jnp.ndarray,
        W1: jnp.ndarray,
        h1: jnp.ndarray,
        W2: jnp.ndarray,
        h2: jnp.ndarray,
        C: Optional[jnp.ndarray] = None,
        use_tanh_A: bool = False,
    ):
        """Initialize shallow PLRNN model from explicit parameter arrays.

        Args:
            A: Diagonal recurrence vector of shape (latent_dim,) or full
                recurrence matrix of shape (latent_dim, latent_dim).
            W1: First layer weight matrix of shape (hidden_dim, latent_dim)
            h1: First layer bias vector of shape (hidden_dim,)
            W2: Second layer weight matrix of shape (latent_dim, hidden_dim)
            h2: Second layer bias vector of shape (latent_dim,)
            C: External-input matrix of shape (latent_dim, externals_dim).
               When None, defaults to a zero-column matrix (no externals).
            use_tanh_A: If True, apply tanh to A in the step function.
        """
        self.A = A
        self.W2 = W2
        self.h2 = h2
        self.W1 = W1
        self.h1 = h1
        if C is None:
            C = jnp.zeros((A.shape[0], 0))
        self.C = C
        self.use_tanh_A = use_tanh_A

    @classmethod
    def random_init(
        cls,
        key: jax.random.PRNGKey,
        latent_dim: int,
        hidden_dim: int,
        externals_dim: int = 0,
        use_tanh_A: bool = False,
    ) -> "shPLRNN":
        """Create shallow PLRNN with randomly initialized parameters.

        Args:
            key: PRNG key for initialization
            latent_dim: Dimension of latent state
            hidden_dim: Dimension of hidden layer
            externals_dim: Dimension of external inputs (default: 0)
            use_tanh_A: If True, apply tanh to A in the step function.
        """
        Akey, W1key, W2key, Ckey = jax.random.split(key, 4)
        if use_tanh_A:
            A_eff = jax.random.uniform(Akey, (latent_dim,), minval=0.9, maxval=0.99)
            A_eff = jnp.clip(A_eff, 1e-6, 1.0 - 1e-6)
            A = jnp.arctanh(A_eff)
            W1 = _uniform_init(W1key, (hidden_dim, latent_dim))
            h1 = jnp.zeros((hidden_dim,))
            W2 = (1 - A_eff).reshape(-1, 1) * _uniform_init(
                W2key, (latent_dim, hidden_dim)
            )
        else:
            A = jax.random.uniform(Akey, (latent_dim,), minval=0, maxval=0.9)
            W1 = _uniform_init(W1key, (hidden_dim, latent_dim))
            h1 = jnp.zeros((hidden_dim,))
            W2 = _uniform_init(W2key, (latent_dim, hidden_dim))
        h2 = jnp.zeros((latent_dim,))
        C = _init_C(Ckey, latent_dim, externals_dim, A, use_tanh_A)
        return cls(A, W1, h1, W2, h2, C=C, use_tanh_A=use_tanh_A)

    @classmethod
    def slow_init(
        cls,
        key: jax.random.PRNGKey,
        fiber_dim: int,
        base_dim: int,
        hidden_dim: int,
        externals_dim: int = 0,
        target_A: float = 0.9999,
        use_tanh_A: bool = True,
    ) -> "shPLRNN":
        """Initialize shPLRNN with slow-init structure.

        Args:
            target_A: Scalar (applied to every unit), a 2-element
                ``[fiber_value, base_value]`` sequence (broadcast to the
                ``fiber_dim`` and ``base_dim`` groups respectively), or a
                length-``latent_dim`` (``fiber_dim + base_dim``) sequence
                giving a per-unit initial effective recurrence value.
        """
        latent_dim = fiber_dim + base_dim
        W1key, W2key, Ckey = jax.random.split(key, 3)
        A, A_factor = _slow_init_A_and_factor(
            fiber_dim, base_dim, target_A, use_tanh_A
        )

        W1 = _uniform_init(W1key, (hidden_dim, latent_dim)) * A_factor.reshape(1, -1)
        h1 = jnp.zeros((hidden_dim,))
        W2 = A_factor.reshape(-1, 1) * _uniform_init(W2key, (latent_dim, hidden_dim))
        h2 = jnp.zeros((latent_dim,))
        C = _slow_init_C(Ckey, latent_dim, externals_dim, A_factor)

        return cls(A, W1, h1, W2, h2, C=C, use_tanh_A=use_tanh_A)

    def _effective_A(self) -> jnp.ndarray:
        """Return the effective recurrence parameters (tanh(A) or raw A)."""
        if self.use_tanh_A:
            return jnn.tanh(self.A)
        return self.A

    def effective_parameters(self) -> dict[str, jnp.ndarray]:
        """Return parameters as used by the dynamics."""
        return {
            "A": self._effective_A(),
            "W1": self.W1,
            "h1": self.h1,
            "W2": self.W2,
            "h2": self.h2,
            "C": self.C,
        }

    def _step(
        self, z: jnp.ndarray, s: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Single step for a single vector, optionally driven by ``s``."""
        A_eff = self._effective_A()
        recurrence = A_eff * z if A_eff.ndim == 1 else A_eff @ z
        out = recurrence + self.W2 @ jnn.relu(self.W1 @ z + self.h1) + self.h2
        if s is not None and self.C.shape[1] > 0:
            out = out + self.C @ s
        return out

    @jax.jit
    def __call__(
        self,
        z: jnp.ndarray,
        s: Optional[jnp.ndarray] = None,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Single step of shallow PLRNN, optionally driven by ``s``."""
        if z.ndim == 1:
            return self._step(z, s)
        if s is None:
            return jax.vmap(lambda zi: self._step(zi, None))(z)
        return jax.vmap(self._step)(z, s)

    @jax.jit
    def jacobian(
        self, z: jnp.ndarray, s: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Analytic full Jacobian of the step function (wrt z)."""
        del s
        A_eff = self._effective_A()
        D = self.W1 @ z > -self.h1

        # W2 @ diag(D) @ W1
        J = (self.W2 * D) @ self.W1

        if A_eff.ndim == 1:
            J = J.at[jnp.arange(len(A_eff)), jnp.arange(len(A_eff))].add(A_eff)
        else:
            J = J + A_eff
        return J

    @jax.jit
    def jacobian_diagonal(
        self, z: jnp.ndarray, s: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Diagonal of the Jacobian of the step function (wrt z)."""
        del s
        A_eff = self._effective_A()
        D = self.W1 @ z > -self.h1

        diag_J = jnp.sum((self.W2 * D) * self.W1.T, axis=1)
        recurrence_diagonal = (
            A_eff if A_eff.ndim == 1 else jnp.diag(A_eff)
        )
        return diag_J + recurrence_diagonal

    @eqx.filter_jit
    def generate(
        self,
        T: int,
        z0: Optional[jnp.ndarray] = None,
        s: Optional[jnp.ndarray] = None,
        process_noise_std: float = 0.0,
        key: Optional[jax.Array] = None,
    ) -> jnp.ndarray:
        """Generate trajectory, optionally driven by external inputs ``s``."""
        return _generate_with_optional_noise(
            self,
            T=T,
            latent_dim=self.A.shape[0],
            z0=z0,
            s=s,
            process_noise_std=process_noise_std,
            key=key,
        )

    @classmethod
    def from_ssm(
        cls,
        recurrent: DiagonalLinearRecurrence | FullLinearRecurrence,
        obs: shPLRNNObs,
    ) -> "shPLRNN":
        """Create shallow PLRNN from state-space model components.

        The externals matrix ``C`` is copied from the recurrent cell unchanged.
        """
        A = recurrent.A
        effective_inputs = getattr(recurrent, "effective_input_parameters", None)
        if effective_inputs is None:
            U, C, h2 = recurrent.U, recurrent.C, recurrent.h
        else:
            U, C, h2 = effective_inputs()
        W1 = obs.W1
        B = obs.W2
        h1 = obs.h1
        W2 = U @ B
        use_tanh_A = getattr(recurrent, "use_tanh_A", False)

        return cls(A, W1, h1, W2, h2, C=C, use_tanh_A=use_tanh_A)


class shPLRNNLowRank(eqx.Module):
    """shPLRNN with low-rank second-layer connectivity ``W2``.

    The effective dense connectivity is ``W2_left @ W2_right`` but the
    forward pass applies the factors directly.
    """

    A: jnp.ndarray
    W1: jnp.ndarray
    h1: jnp.ndarray
    W2_left: jnp.ndarray
    W2_right: jnp.ndarray
    h2: jnp.ndarray
    C: jnp.ndarray
    w2_rank: int = eqx.field(static=True)
    use_tanh_A: bool = eqx.field(static=True, default=False)

    def __init__(
        self,
        A: jnp.ndarray,
        W1: jnp.ndarray,
        h1: jnp.ndarray,
        W2_left: jnp.ndarray,
        W2_right: jnp.ndarray,
        h2: jnp.ndarray,
        C: Optional[jnp.ndarray] = None,
        use_tanh_A: bool = False,
    ):
        """Initialize shallow PLRNN from low-rank W2 factors."""
        if W2_left.shape[1] != W2_right.shape[0]:
            raise ValueError(
                "W2_left and W2_right must share their rank dimension "
                f"(got {W2_left.shape} and {W2_right.shape})."
            )
        if W2_left.shape[0] != A.shape[0] or W2_right.shape[1] != W1.shape[0]:
            raise ValueError(
                "Low-rank W2 factors must have shapes "
                "(latent_dim, w2_rank) and (w2_rank, hidden_dim)."
            )
        self.A = A
        self.W1 = W1
        self.h1 = h1
        self.W2_left = W2_left
        self.W2_right = W2_right
        self.h2 = h2
        if C is None:
            C = jnp.zeros((A.shape[0], 0))
        self.C = C
        self.w2_rank = int(W2_left.shape[1])
        self.use_tanh_A = use_tanh_A

    @classmethod
    def random_init(
        cls,
        key: jax.random.PRNGKey,
        latent_dim: int,
        hidden_dim: int,
        w2_rank: int,
        externals_dim: int = 0,
        use_tanh_A: bool = False,
    ) -> "shPLRNNLowRank":
        """Create low-rank shPLRNN with randomly initialized parameters."""
        w2_rank = _validate_w2_rank(w2_rank, latent_dim, hidden_dim)
        Akey, W1key, W2key, Ckey = jax.random.split(key, 4)
        W1 = _uniform_init(W1key, (hidden_dim, latent_dim))
        h1 = jnp.zeros((hidden_dim,))
        W2_left, W2_right = _low_rank_w2_init(W2key, latent_dim, hidden_dim, w2_rank)
        if use_tanh_A:
            A_eff = jax.random.uniform(Akey, (latent_dim,), minval=0.9, maxval=0.99)
            A_eff = jnp.clip(A_eff, 1e-6, 1.0 - 1e-6)
            A = jnp.arctanh(A_eff)
            # Same row scaling as the dense shPLRNN.random_init (1 - A_eff).
            W2_left, W2_right = _apply_low_rank_w2_latent_scale(
                W2_left, W2_right, 1 - A_eff
            )
        else:
            A = jax.random.uniform(Akey, (latent_dim,), minval=0, maxval=0.9)
        h2 = jnp.zeros((latent_dim,))
        C = _init_C(Ckey, latent_dim, externals_dim, A, use_tanh_A)
        return cls(A, W1, h1, W2_left, W2_right, h2, C=C, use_tanh_A=use_tanh_A)

    @classmethod
    def slow_init(
        cls,
        key: jax.random.PRNGKey,
        fiber_dim: int,
        base_dim: int,
        hidden_dim: int,
        w2_rank: int,
        externals_dim: int = 0,
        target_A: float = 0.9999,
        use_tanh_A: bool = True,
    ) -> "shPLRNNLowRank":
        """Initialize low-rank shPLRNN with slow-init structure.

        Args:
            target_A: Scalar (applied to every unit), a 2-element
                ``[fiber_value, base_value]`` sequence (broadcast to the
                ``fiber_dim`` and ``base_dim`` groups respectively), or a
                length-``latent_dim`` (``fiber_dim + base_dim``) sequence
                giving a per-unit initial effective recurrence value.
        """
        latent_dim = fiber_dim + base_dim
        w2_rank = _validate_w2_rank(w2_rank, latent_dim, hidden_dim)
        W1key, W2key, Ckey = jax.random.split(key, 3)
        A, A_factor = _slow_init_A_and_factor(
            fiber_dim, base_dim, target_A, use_tanh_A
        )

        W1 = _uniform_init(W1key, (hidden_dim, latent_dim)) * A_factor.reshape(1, -1)
        h1 = jnp.zeros((hidden_dim,))

        W2_left, W2_right = _low_rank_w2_init(W2key, latent_dim, hidden_dim, w2_rank)
        W2_left, W2_right = _apply_low_rank_w2_latent_scale(
            W2_left, W2_right, A_factor
        )

        h2 = jnp.zeros((latent_dim,))
        C = _slow_init_C(Ckey, latent_dim, externals_dim, A_factor)
        return cls(A, W1, h1, W2_left, W2_right, h2, C=C, use_tanh_A=use_tanh_A)

    def _effective_A(self) -> jnp.ndarray:
        """Return the effective diagonal recurrence (tanh(A) or raw A)."""
        if self.use_tanh_A:
            return jnn.tanh(self.A)
        return self.A

    def _effective_W2(self) -> jnp.ndarray:
        """Return the dense W2 represented by the low-rank factors."""
        return self.W2_left @ self.W2_right

    def effective_parameters(self) -> dict[str, jnp.ndarray]:
        """Return parameters as used by the dynamics."""
        return {
            "A": self._effective_A(),
            "W1": self.W1,
            "h1": self.h1,
            "W2": self._effective_W2(),
            "h2": self.h2,
            "C": self.C,
        }

    def _step(
        self, z: jnp.ndarray, s: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Single step for a single vector, optionally driven by ``s``."""
        hidden = jnn.relu(self.W1 @ z + self.h1)
        out = self._effective_A() * z + self.W2_left @ (self.W2_right @ hidden) + self.h2
        if s is not None and self.C.shape[1] > 0:
            out = out + self.C @ s
        return out

    @jax.jit
    def __call__(
        self,
        z: jnp.ndarray,
        s: Optional[jnp.ndarray] = None,
        *,
        key: Optional[jax.random.PRNGKey] = None,
    ) -> jnp.ndarray:
        """Single step of low-rank shallow PLRNN, optionally driven by ``s``."""
        if z.ndim == 1:
            return self._step(z, s)
        if s is None:
            return jax.vmap(lambda zi: self._step(zi, None))(z)
        return jax.vmap(self._step)(z, s)

    @jax.jit
    def jacobian(
        self, z: jnp.ndarray, s: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Analytic full Jacobian of the step function (wrt z)."""
        del s
        A_eff = self._effective_A()
        W2 = self._effective_W2()
        D = self.W1 @ z > -self.h1
        J = (W2 * D) @ self.W1
        J = J.at[jnp.arange(len(A_eff)), jnp.arange(len(A_eff))].add(A_eff)
        return J

    @jax.jit
    def jacobian_diagonal(
        self, z: jnp.ndarray, s: Optional[jnp.ndarray] = None
    ) -> jnp.ndarray:
        """Diagonal of the Jacobian of the step function (wrt z)."""
        del s
        A_eff = self._effective_A()
        W2 = self._effective_W2()
        D = self.W1 @ z > -self.h1
        diag_J = jnp.sum((W2 * D) * self.W1.T, axis=1)
        return diag_J + A_eff

    @eqx.filter_jit
    def generate(
        self,
        T: int,
        z0: Optional[jnp.ndarray] = None,
        s: Optional[jnp.ndarray] = None,
        process_noise_std: float = 0.0,
        key: Optional[jax.Array] = None,
    ) -> jnp.ndarray:
        """Generate trajectory, optionally driven by external inputs ``s``."""
        return _generate_with_optional_noise(
            self,
            T=T,
            latent_dim=self.A.shape[0],
            z0=z0,
            s=s,
            process_noise_std=process_noise_std,
            key=key,
        )

