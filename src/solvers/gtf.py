"""GTF (Generalized Teacher Forcing) solve functions.

Provides two solvers:
- gtf_deer_solve: GTF-DEER; observation
  window ``data`` has shape ``(T + 1, obs_dim)``, with ``obs_B`` required and
  optional ``B_pinv`` (defaults to ``jnp.linalg.pinv(obs_B)`` when omitted).
  Use ``gtf_deer_P_matrices`` to precompute shared ``P_t`` when vmapping over
  batches that share the same observation operators and alpha schedule.
- gtf_seq_solve: GTF with sequential scan (used by method "gtf"); ``alpha``
  may be a scalar or a per-step schedule, as for ``gtf_deer_solve``

All GTF solvers optionally accept an external-input sequence ``inputs`` of
shape ``(T, externals_dim)`` that is threaded through the step function as
``model(z_forced, s_t)``.
"""

from typing import Optional

import jax
import jax.numpy as jnp
import equinox as eqx

from .deer import seq1d


def _check_unbatched(name, data, initial_state=None, inputs=None):
    """Require a single (unbatched) sequence; batch with ``jax.vmap`` instead.

    The forcing is applied as ``P @ z`` on a single latent vector, so a batched
    ``(B, M)`` state would be wrong (or silently mis-shaped when ``B == M``).
    These are static shape checks and cost nothing under ``jit``.
    """
    if data.ndim != 2:
        raise ValueError(
            f"{name}: expected data of shape (time, obs_dim), got {data.shape}; "
            "use jax.vmap to batch over sequences."
        )
    if initial_state is not None and jnp.ndim(initial_state) != 1:
        raise ValueError(
            f"{name}: expected initial_state of shape (latent_dim,), got "
            f"{jnp.shape(initial_state)}; use jax.vmap to batch over sequences."
        )
    if inputs is not None and inputs.ndim != 2:
        raise ValueError(
            f"{name}: expected inputs of shape (time, externals_dim), got "
            f"{inputs.shape}; use jax.vmap to batch over sequences."
        )


def _alpha_dtype(B_pinv, obs_B, dtype=None):
    """Float dtype for alpha: the widest of ``B_pinv``, ``obs_B`` and ``dtype``.

    Including the observation matrices keeps alpha in float64 when the model is
    float64 but the data file is float32.
    """
    dtypes = [B_pinv.dtype, obs_B.dtype] + ([] if dtype is None else [dtype])
    return jnp.result_type(*dtypes, float)


def _gtf_deer_P_t_stack(B_pinv, obs_B, alpha_t):
    """Stack ``P[t] = I - alpha_t[t] * B_pinv @ obs_B`` for each time row."""
    M = B_pinv.shape[0]
    K = B_pinv @ obs_B
    return jnp.eye(M, dtype=K.dtype) - alpha_t[:, None, None] * K


def _gtf_deer_P_broadcast_constant(B_pinv, obs_B, alpha_scalar, T: int, *, dtype):
    """``P_t[t]`` all equal ``I - alpha * K`` (single ``M×M`` matmul + broadcast)."""
    K = B_pinv @ obs_B
    M = B_pinv.shape[0]
    adt = _alpha_dtype(B_pinv, obs_B, dtype)
    a = jnp.asarray(alpha_scalar, dtype=adt)
    P = jnp.eye(M, dtype=K.dtype) - a * K
    return jnp.broadcast_to(P, (T, M, M))


def _gtf_deer_P_warmup_then_scalar(B_pinv, obs_B, alpha_scalar, T: int, W, *, dtype):
    """Piecewise schedule: ``alpha=1`` for ``t < W``, else ``alpha=alpha_scalar``.

    Builds only ``P_w = I - K`` and ``P_a = I - alpha_scalar * K``, then
    ``where`` along time — no per-step matmul with ``K``.
    """
    K = B_pinv @ obs_B
    M = B_pinv.shape[0]
    adt = _alpha_dtype(B_pinv, obs_B, dtype)
    one = jnp.ones((), dtype=adt)
    a = jnp.asarray(alpha_scalar, dtype=adt)
    P_w = jnp.eye(M, dtype=K.dtype) - one * K
    P_a = jnp.eye(M, dtype=K.dtype) - a * K
    t = jnp.arange(T)
    return jnp.where((t < W)[:, None, None], P_w, P_a)


def gtf_deer_P_matrices(
    B_pinv,
    obs_B,
    alpha,
    T: int,
    *,
    dtype=None,
    warmup_steps=None,
):
    """Precompute per-step forcing projectors shared across batched ``gtf_deer_solve`` calls.

    Returns ``P_t`` of shape ``(T, M, M)`` with ``P_t[t] = I - alpha_t[t] * K``,
    ``K = B_pinv @ obs_B``. When ``jax.vmap`` batches over observation windows
    only, ``B_pinv``, ``obs_B``, and ``alpha`` are identical for every batch
    row; computing ``P_t`` once (outside the map) avoids repeating the same
    matmuls inside each mapped instance.

    For the common case of **scalar** ``alpha`` and optional **warmup**
    (``alpha_t = 1`` for ``t < warmup_steps``, then ``alpha``), only two
    distinct ``M×M`` projectors are formed and repeated along time via
    ``broadcast_to`` / ``where`` instead of scaling ``K`` once per step.

    Args:
        B_pinv: Shape ``(M, N)``.
        obs_B: Shape ``(N, M)``.
        alpha: Scalar, or length-``T`` schedule (broadcast to length ``T``).
        T: Number of transitions, ``data.shape[0] - 1``.
        dtype: Optional dtype of the data; ``alpha`` uses the widest of this,
            ``B_pinv`` and ``obs_B``.
        warmup_steps: If set and ``> 0``, ``alpha`` must be a scalar (0-d or
            size-1); ``P_t`` uses ``alpha=1`` for ``t < warmup_steps`` and this
            ``alpha`` thereafter. If ``0`` or ``None``, scalar ``alpha`` uses a
            single broadcast projector.

    Returns:
        ``P_t`` of shape ``(T, M, M)``.
    """
    adt = _alpha_dtype(B_pinv, obs_B, dtype)
    alpha_arr = jnp.asarray(alpha, dtype=adt)
    if warmup_steps is not None and warmup_steps > 0:
        if alpha_arr.size != 1:
            raise ValueError(
                "gtf_deer_P_matrices: warmup_steps>0 requires scalar alpha, "
                f"got shape {alpha_arr.shape}."
            )
        return _gtf_deer_P_warmup_then_scalar(
            B_pinv, obs_B, alpha_arr.reshape(()), T, warmup_steps, dtype=dtype
        )
    if alpha_arr.size == 1:
        return _gtf_deer_P_broadcast_constant(
            B_pinv, obs_B, alpha_arr.reshape(()), T, dtype=dtype
        )
    alpha_t = jnp.broadcast_to(jnp.reshape(alpha_arr, (-1,)), (T,))
    return _gtf_deer_P_t_stack(B_pinv, obs_B, alpha_t)


@eqx.filter_jit
def gtf_deer_solve(
    model,
    data,
    *,
    obs_B,
    B_pinv=None,
    P_t=None,
    inputs=None,
    alpha=0.5,
    targets_as_init=False,
    use_custom_jacobian=False,
    initial_state=None,
    yinit_guess=None,
    max_iter: int = 10000,
    quasi: bool = False,
    scan_backend: str = "local",
    scan_num_devices: int = 1,
    freeze_prefix: bool = False,
    tol: Optional[float] = None,
):
    """Solve with GTF + DEER (teacher forcing with parallel Newton iteration).

    Uses linear observation forcing
        P_t = I - alpha_t * B_pinv @ obs_B
        Z_target_t = alpha_t * z_obs_t
        z_next = model(P_t @ z + Z_target_t, s_t)
    where ``z_obs_t`` is the latent projection of the observation at time ``t``
    from the contiguous window ``data``.

    Args:
        model: Recurrent model with ``model.A.shape[0]`` as latent_dim.
        data: Observation window of shape ``(T + 1, obs_dim)`` (consecutive frames).
        obs_B: Observation matrix, shape ``(N, M)`` with ``N = obs_dim``.
        B_pinv: Optional left inverse / pseudoinverse, shape ``(M, N)``. If omitted,
            uses ``jnp.linalg.pinv(obs_B)``.
        P_t: Optional precomputed stack ``(T, M, M)`` of ``I - alpha_t * B_pinv @ obs_B``.
            When batching with ``vmap`` over ``data`` only, pass the result of
            ``gtf_deer_P_matrices`` computed once outside the map. Must be
            consistent with the same ``alpha``, ``B_pinv``, and ``obs_B`` used for
            ``Z_target`` inside this call.
        inputs: Optional external inputs of shape ``(T, externals_dim)``.
        alpha: Scalar in ``[0, 1]``, or a length-``T`` vector of per-step values.
        targets_as_init: If True, use projected trajectory as Newton initial guess.
        use_custom_jacobian: If True, use model's analytic Jacobian methods.
        initial_state: Optional initial state; defaults to first projected signal.
        yinit_guess: Optional ``(T, M)`` trajectory guess for Newton.
        max_iter: Maximum Newton iterations. Ignored when ``freeze_prefix`` is
            True.
        quasi: Use diagonal (quasi-Newton) Jacobians.
        scan_backend: ``"local"`` or ``"distributed"`` scan.
        scan_num_devices: Number of devices used by a distributed scan.
        freeze_prefix: Freeze the converged prefix each iteration so that DEER
            stops after at most T iterations, regardless of ``max_iter`` (see
            ``deer.seq1d``).
        tol: Newton convergence tolerance; None selects the dtype default
            (1e-4 float32, 1e-7 float64).

    Returns:
        Tuple of ``(states, newton_iters)``.
    """
    _check_unbatched("gtf_deer_solve", data, initial_state, inputs)
    if B_pinv is None:
        dt = jnp.result_type(data.dtype, obs_B.dtype, jnp.float32)
        B_pinv = jnp.linalg.pinv(obs_B.astype(dt)).astype(obs_B.dtype)

    T = data.shape[0] - 1
    all_proj = data @ B_pinv.T

    alpha_arr = jnp.asarray(alpha, dtype=_alpha_dtype(B_pinv, obs_B, data.dtype))
    alpha_t = jnp.broadcast_to(jnp.reshape(alpha_arr, (-1,)), (T,))
    Z_target = alpha_t[:, None] * all_proj[:-1]
    if yinit_guess is None and targets_as_init:
        yinit_guess = all_proj[1:]

    if P_t is None:
        if alpha_arr.size == 1:
            P_t = _gtf_deer_P_broadcast_constant(
                B_pinv,
                obs_B,
                alpha_arr.reshape(()),
                T,
                dtype=data.dtype,
            )
        else:
            P_t = _gtf_deer_P_t_stack(B_pinv, obs_B, alpha_t)

    if initial_state is None:
        initial_state = all_proj[0]

    has_inputs = inputs is not None
    if has_inputs:
        xinput = (Z_target, inputs, P_t)

        def f(z, u, p):
            z_target, s_t, P = u
            model = p
            return model(P @ z + z_target, s_t)
    else:
        inputs_placeholder = jnp.zeros((T, 0), dtype=data.dtype)
        xinput = (Z_target, inputs_placeholder, P_t)

        def f(z, u, p):
            z_target, _s_t, P = u
            model = p
            return model(P @ z + z_target)

    jac_func = None
    if use_custom_jacobian:
        if quasi:

            def jac_func(z, u, p):
                z_target, s_t, P = u
                model = p
                z_forced = P @ z + z_target
                J = model.jacobian(z_forced, s_t)
                return jnp.sum(J * P.T, axis=1)
        else:

            def jac_func(z, u, p):
                z_target, s_t, P = u
                model = p
                z_forced = P @ z + z_target
                return model.jacobian(z_forced, s_t) @ P

    states, newton_iters = seq1d(
        f,
        initial_state,
        xinput,
        model,
        max_iter=max_iter,
        quasi=quasi,
        yinit_guess=yinit_guess,
        jac_func=jac_func,
        scan_backend=scan_backend,
        scan_num_devices=scan_num_devices,
        freeze_prefix=freeze_prefix,
        tol=tol,
    )
    return states, newton_iters


@eqx.filter_jit
def gtf_seq_solve(
    model,
    forcing_signals,
    inputs=None,
    alpha=0.5,
    initial_state=None,
    B_pinv=None,
    obs_B=None,
):
    """Solve with GTF using sequential scan (no DEER).

    Uses linear observation model forcing:
        P_t = I - alpha_t * B_pinv @ obs_B
        Z_target_t = alpha_t * forcing_signals[t] @ B_pinv.T
        z_next = model(P_t @ z + Z_target_t, s_t)

    Args:
        model: Recurrent model with model.A.shape[0] as latent_dim.
        forcing_signals: Observed data of shape (T, N).
        inputs: Optional external inputs of shape (T, externals_dim).
        alpha: Forcing strength in [0, 1]: a scalar, or a length-``T`` vector of
            per-step values (e.g. ``1`` during warmup, then ``alpha``).
        initial_state: Optional initial state; defaults to first projected signal.
        obs_B: Observation matrix, shape (N, M). Required.
        B_pinv: Precomputed pseudoinverse of obs matrix, shape (M, N). If omitted,
            uses ``jnp.linalg.pinv(obs_B)``.
    Returns:
        states: Latent trajectory of shape (T, M).
    """
    if obs_B is None:
        raise ValueError("gtf_seq_solve requires obs_B (LinearObs observation matrix).")
    _check_unbatched("gtf_seq_solve", forcing_signals, initial_state, inputs)
    if B_pinv is None:
        B_pinv = jnp.linalg.pinv(obs_B)

    M = B_pinv.shape[0]
    T = forcing_signals.shape[0]
    proj = forcing_signals @ B_pinv.T
    K = B_pinv @ obs_B
    eye = jnp.eye(M)

    if initial_state is None:
        initial_state = proj[0]

    alpha_arr = jnp.asarray(alpha)
    if alpha_arr.size == 1:
        # Constant forcing: build P once outside the scan.
        a = alpha_arr.reshape(())
        P = eye - a * K
        Z_target = a * proj

        def forced(z, t_inputs):
            return P @ z + t_inputs[0]

        xs = (Z_target,)
    else:
        alpha_t = jnp.broadcast_to(jnp.reshape(alpha_arr, (-1,)), (T,))
        Z_target = alpha_t[:, None] * proj

        def forced(z, t_inputs):
            z_target, a_t = t_inputs[0], t_inputs[1]
            return (eye - a_t * K) @ z + z_target

        xs = (Z_target, alpha_t)

    if inputs is not None:

        def f(z, u):
            z_next = model(forced(z, u[:-1]), u[-1])
            return z_next, z_next

        xs = (*xs, inputs)
    else:

        def f(z, u):
            z_next = model(forced(z, u))
            return z_next, z_next

    _, states = jax.lax.scan(f, initial_state, xs)
    return states
