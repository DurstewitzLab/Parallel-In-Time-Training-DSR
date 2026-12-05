""" deer.py
Code adapted from the original DEER codebase by Lim et al. (2024): https://github.com/machine-discovery/deer
Based on commit: 17b0b625d3413cb3251418980fb78916e5dacfaa (1/18/24)
Copyright (c) 2023, Machine Discovery Ltd
Licensed under the BSD 3-Clause License (see licenses/BSD-3-Clause-DEER.txt).

Modifications for benchmarking and quasi-DEER by Xavier Gonzalez (2024): https://github.com/lindermanlab/elk
Copyright (c) 2024, Linderman Lab
Licensed under the BSD 3-Clause License (see licenses/BSD-3-Clause-ELK.txt).

Further adapted by Florian Hess (2026) for usage in GTF-DEER.
These modifications are licensed under the Apache License 2.0 (see LICENSE)."""

from functools import partial
from typing import Any, Callable, Optional

import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec as P

from .distributed_scan import (
    _sequence_mesh,
    affine_scan_in_mesh,
    distributed_affine_scan,
)


# ------------------------------------------------------------------ #
#  Public API                                                         #
# ------------------------------------------------------------------ #


def seq1d(
    func: Callable[[jnp.ndarray, Any, Any], jnp.ndarray],
    y0: jnp.ndarray,
    xinp: Any,
    params: Any,
    yinit_guess: Optional[jnp.ndarray] = None,
    max_iter: int = 10000,
    quasi: bool = False,
    jac_func: Optional[Callable[[jnp.ndarray, Any, Any], jnp.ndarray]] = None,
    scan_backend: str = "local",
    scan_num_devices: int = 1,
    freeze_prefix: bool = False,
    tol: Optional[float] = None,
):
    """Solve y[i+1] = func(y[i], x[i], params) via DEER for order-1 RNNs.

    Arguments
    ---------
    func: (y, x, params) -> y_next.  Shapes: (ny,), (*nx,), Any.
    y0: Initial condition (ny,).
    xinp: External input pytree with leading dim nsamples.
    params: Parameters forwarded to func.
    yinit_guess: Initial guess (nsamples, ny), or None for zeros.
    max_iter: Maximum Newton iterations. Ignored when freeze_prefix is True,
        which needs at most T iterations.
    quasi: Use diagonal (quasi-Newton) Jacobians.
    jac_func: Custom Jacobian (y, x, params) -> (ny, ny) or (ny,) when quasi.
    scan_backend: ``"local"`` or ``"distributed"``.
    scan_num_devices: Number of devices used by the distributed scan.
    freeze_prefix: Freeze a prefix of states that are known to be correct,
        so the solver needs at most T iterations even in floating point. In
        each iteration, every state up to the first one whose fixed-point
        residual |y[t] - func(y[t-1])| exceeds tol is frozen. That state is
        set exactly to func(y[t-1]). The frozen part is fed to the scan as
        constant elements (A=0, b=value), which cuts round-off propagation
        from y0. The frozen prefix grows by at least one state per iteration,
        so the solver stops after at most T iterations; max_iter is ignored.
    tol: Convergence tolerance, used for the stopping criterion and the
        freeze_prefix residual test. None selects the dtype default
        (1e-4 for float32, 1e-7 for float64).

    Returns
    -------
    (yt, newton_iters): solution (nsamples, ny) and iteration count.
    """
    if scan_backend not in ("local", "distributed"):
        raise ValueError(
            f"Unknown scan backend {scan_backend!r}; expected 'local' or "
            "'distributed'."
        )
    if scan_num_devices < 1:
        raise ValueError("scan_num_devices must be positive.")

    xinp_flat = jax.tree_util.tree_flatten(xinp)[0][0]
    dtype = jnp.result_type(xinp_flat, jnp.float_)

    if yinit_guess is None:
        yinit_guess = jnp.zeros((xinp_flat.shape[0], y0.shape[-1]), dtype=dtype)
    else:
        yinit_guess = yinit_guess.astype(dtype)

    return _deer_iteration(
        func,
        max_iter,
        quasi,
        jac_func,
        scan_backend,
        scan_num_devices,
        freeze_prefix,
        tol,
        y0,
        params,
        xinp,
        yinit_guess,
    )


# ------------------------------------------------------------------ #
#  Helpers: shift, Jacobians & linear solve                           #
# ------------------------------------------------------------------ #


def _shift(yt: jnp.ndarray, y0: jnp.ndarray, scan_backend: str, num_devices: int):
    """Return the predecessors [y0, yt[0], ..., yt[-2]] of each state.

    Inside a ``seq`` mesh, each device's first predecessor is the final state
    of the preceding device's time chunk.
    """
    if scan_backend == "mesh":
        permutation = [(index, index + 1) for index in range(num_devices - 1)]
        previous_chunk_last = jax.lax.ppermute(yt[-1], "seq", permutation)
        y0 = jnp.where(jax.lax.axis_index("seq") == 0, y0, previous_chunk_last)
    return jnp.concatenate((y0[None], yt[:-1]), axis=0)


def _neg_jacobians(func, jac_func, quasi, y_shifted, xinput, params):
    """G[t] = -d func / d y at each predecessor: (T, ny, ny), or (T, ny) if quasi."""
    if jac_func is not None:
        return -jax.vmap(jac_func, in_axes=(0, 0, None))(y_shifted, xinput, params)
    raw = jax.vmap(jax.jacfwd(func, argnums=0), in_axes=(0, 0, None))(
        y_shifted, xinput, params
    )
    return -jax.vmap(jnp.diag)(raw) if quasi else -raw


def _binary_op_full(elem_i, elem_j):
    """Associative operator for full-matrix recurrence."""
    gi, hi = elem_i
    gj, hj = elem_j
    return gj @ gi, jnp.einsum("...ij,...j->...i", gj, hi) + hj


def _binary_op_diag(elem_i, elem_j):
    """Associative operator for diagonal recurrence."""
    gi, hi = elem_i
    gj, hj = elem_j
    return gj * gi, gj * hi + hj


def _apply_full(elem, state):
    mat, offset = elem
    return jnp.einsum("...ij,...j->...i", mat, state) + offset


def _apply_diag(elem, state):
    diagonal, offset = elem
    return diagonal * state + offset


def _solve_linear(
    gmat: jnp.ndarray,
    rhs: jnp.ndarray,
    y0: jnp.ndarray,
    *,
    quasi: bool,
    scan_backend: str = "local",
    scan_num_devices: int = 1,
) -> jnp.ndarray:
    """Solve y[i+1] + G[i] @ y[i] = rhs[i] with an associative scan.

    Evaluates the recurrence y[i+1] = -G[i] @ y[i] + rhs[i], y[0] = y0.

    Args:
        gmat: (T, ny, ny) G-matrices, or (T, ny) diagonals when ``quasi``.
        rhs:  (T, ny) right-hand side vectors.
        y0:   (ny,) initial condition.

    Returns:
        (T, ny), the solution *excluding* y0 (i.e. y[1], ..., y[T]).
    """
    mats = -gmat
    if quasi:
        combine, apply = _binary_op_diag, _apply_diag
        unit = jnp.ones(mats.shape[-1], dtype=mats.dtype)
    else:
        combine, apply = _binary_op_full, _apply_full
        unit = jnp.eye(mats.shape[-1], dtype=mats.dtype)
    identity = (unit, jnp.zeros_like(y0, dtype=rhs.dtype))

    if scan_backend == "local":
        prefixes = jax.lax.associative_scan(combine, (mats, rhs))
        return apply(prefixes, y0)
    if scan_backend == "distributed":
        return distributed_affine_scan(
            combine, apply, (mats, rhs), identity, y0, num_devices=scan_num_devices
        )
    if scan_backend == "mesh":
        return affine_scan_in_mesh(combine, apply, (mats, rhs), identity, y0)
    raise ValueError(f"Unknown scan backend: {scan_backend!r}")


_solve_linear_full = partial(_solve_linear, quasi=False)
_solve_linear_diag = partial(_solve_linear, quasi=True)


def _divides_evenly(scan_backend, length, scan_num_devices):
    """Whether the time axis can be sharded directly across the scan devices.

    Otherwise the distributed backend pads and shards each linear solve
    separately (see ``distributed_affine_scan``).
    """
    return scan_backend == "distributed" and length % scan_num_devices == 0


# ------------------------------------------------------------------ #
#  Core iteration with custom_vjp                                     #
# ------------------------------------------------------------------ #


@partial(jax.custom_vjp, nondiff_argnums=(0, 1, 2, 3, 4, 5, 6, 7))
def _deer_iteration(
    func,
    max_iter,
    quasi,
    jac_func,
    scan_backend,
    scan_num_devices,
    freeze_prefix,
    tol,
    # --- differentiable ---
    y0,
    params,
    xinput,
    yinit_guess,
):
    yt, _, samp_iters = _newton_loop(
        func,
        y0,
        params,
        xinput,
        yinit_guess,
        max_iter=max_iter,
        quasi=quasi,
        jac_func=jac_func,
        scan_backend=scan_backend,
        scan_num_devices=scan_num_devices,
        freeze_prefix=freeze_prefix,
        tol=tol,
    )
    return (yt, samp_iters)


def _deer_fwd(
    func,
    max_iter,
    quasi,
    jac_func,
    scan_backend,
    scan_num_devices,
    freeze_prefix,
    tol,
    y0,
    params,
    xinput,
    yinit_guess,
):
    yt, gmat, samp_iters = _newton_loop(
        func,
        y0,
        params,
        xinput,
        yinit_guess,
        max_iter=max_iter,
        quasi=quasi,
        jac_func=jac_func,
        scan_backend=scan_backend,
        scan_num_devices=scan_num_devices,
        freeze_prefix=freeze_prefix,
        tol=tol,
    )
    resid = (yt, gmat, xinput, params, y0)
    return (yt, samp_iters), resid


def _deer_bwd(
    func,
    max_iter,
    quasi,
    jac_func,
    scan_backend,
    scan_num_devices,
    freeze_prefix,
    tol,
    resid,
    grad_out,
):
    # max_iter, jac_func, freeze_prefix and tol only affect the forward solve;
    # the backward pass reuses its final Jacobians.
    del max_iter, jac_func, freeze_prefix, tol
    yt, gmat, xinput, params, y0 = resid
    grad_yt = grad_out[0]

    if not _divides_evenly(scan_backend, yt.shape[0], scan_num_devices):
        return _deer_bwd_core(
            func, quasi, scan_backend, scan_num_devices, resid, grad_yt
        )

    def per_device(local_yt, local_gmat, local_xinput, params_, y0_, local_grad):
        grad_y0, grad_params, grad_xinput, _ = _deer_bwd_core(
            func,
            quasi,
            "mesh",
            scan_num_devices,
            (local_yt, local_gmat, local_xinput, params_, y0_),
            local_grad,
        )
        return grad_y0, grad_params, grad_xinput

    grad_y0, grad_params, grad_xinput = jax.shard_map(
        per_device,
        mesh=_sequence_mesh(scan_num_devices),
        in_specs=(P("seq"), P("seq"), P("seq"), P(), P(), P("seq")),
        out_specs=(P(), P(), P("seq")),
    )(yt, gmat, xinput, params, y0, grad_yt)
    return grad_y0, grad_params, grad_xinput, None


def _deer_bwd_core(func, quasi, scan_backend, scan_num_devices, resid, grad_yt):
    yt, gmat, xinput, params, y0 = resid

    # VJP through the linear solve -> grad_rhs, grad_y0. The solve is linear in
    # rhs, so the rhs value used as linearisation point is irrelevant (zeros).
    rhs = jnp.zeros(yt.shape, dtype=yt.dtype)
    if scan_backend == "mesh":
        rhs = jax.lax.pcast(rhs, ("seq",), to="varying")
    solve_fn = partial(
        _solve_linear,
        quasi=quasi,
        scan_backend=scan_backend,
        scan_num_devices=scan_num_devices,
    )
    _, solve_vjp = jax.vjp(solve_fn, gmat, rhs, y0)
    _, grad_rhs, grad_y0 = solve_vjp(grad_yt)

    # VJP through the function evaluation -> grad_xinput, grad_params
    y_shifted = _shift(yt, y0, scan_backend, scan_num_devices)
    func_v = jax.vmap(func, in_axes=(0, 0, None))
    _, func_vjp = jax.vjp(func_v, y_shifted, xinput, params)
    _, grad_xinput, grad_params = func_vjp(grad_rhs)

    return grad_y0, grad_params, grad_xinput, None  # None for yinit_guess


_deer_iteration.defvjp(_deer_fwd, _deer_bwd)


# ------------------------------------------------------------------ #
#  Newton loop                                                        #
# ------------------------------------------------------------------ #


def _newton_loop(
    func,
    y0,
    params,
    xinput,
    yinit_guess,
    *,
    max_iter,
    quasi,
    jac_func,
    scan_backend,
    scan_num_devices,
    freeze_prefix,
    tol,
):
    """Run the Newton iteration; returns (yt, final Jacobians, iterations)."""
    loop = partial(
        _newton_loop_impl,
        func,
        max_iter=max_iter,
        quasi=quasi,
        jac_func=jac_func,
        scan_num_devices=scan_num_devices,
        freeze_prefix=freeze_prefix,
        tol=tol,
    )
    if not _divides_evenly(scan_backend, yinit_guess.shape[0], scan_num_devices):
        return loop(y0, params, xinput, yinit_guess, scan_backend=scan_backend)

    # Shard the whole Newton loop over time; devices exchange chunk
    # boundaries and the convergence error inside the loop.
    return jax.shard_map(
        partial(loop, scan_backend="mesh"),
        mesh=_sequence_mesh(scan_num_devices),
        in_specs=(P(), P(), P("seq"), P("seq")),
        out_specs=(P("seq"), P("seq"), P()),
    )(y0, params, xinput, yinit_guess)


def _newton_loop_impl(
    func,
    y0,
    params,
    xinput,
    yinit_guess,
    *,
    max_iter,
    quasi,
    jac_func,
    scan_backend,
    scan_num_devices,
    freeze_prefix,
    tol,
):
    """Newton iteration with early stopping.

    Returns (yt, gmat, samp_iters), where gmat are the Jacobians at the
    converged trajectory (reused by the backward pass).
    """
    solve_fn = partial(
        _solve_linear,
        quasi=quasi,
        scan_backend=scan_backend,
        scan_num_devices=scan_num_devices,
    )
    func_v = jax.vmap(func, in_axes=(0, 0, None))

    dtype = yinit_guess.dtype
    if tol is None:
        tol = 1e-7 if dtype == jnp.float64 else 1e-4

    def _linearise(yt):
        """Return (G, f(y_shifted), y_shifted) at the current trajectory."""
        y_shifted = _shift(yt, y0, scan_backend, scan_num_devices)
        gmat = _neg_jacobians(func, jac_func, quasi, y_shifted, xinput, params)
        return gmat, func_v(y_shifted, xinput, params), y_shifted

    def _rhs(gmat, fs, y_shifted):
        if quasi:
            return fs + gmat * y_shifted
        return fs + jnp.einsum("...ij,...j->...i", gmat, y_shifted)

    def _sanitise(yt_next):
        # Keep a diverging iterate finite: clip blow-ups and reset NaNs to 0 so
        # the loop can continue (or stop at max_iter).
        yt_next = jnp.clip(yt_next, -1e8, 1e8)
        return jnp.where(jnp.isnan(yt_next), 0.0, yt_next)

    def _max_change(yt_next, yt):
        err = jnp.max(jnp.abs(yt_next - yt))
        if scan_backend == "mesh":
            err = jax.lax.pmax(err, "seq")
        return err

    # -- one plain Newton step ---------------------------------------------
    def iter_func(carry):
        err, yt, iiter = carry
        gmat, fs, y_shifted = _linearise(yt)
        yt_next = _sanitise(solve_fn(gmat, _rhs(gmat, fs, y_shifted), y0))
        return _max_change(yt_next, yt), yt_next, iiter + 1

    def cond_func(carry):
        err, _, iiter = carry
        return jnp.logical_and(err > tol, iiter < max_iter)

    # -- one Newton step with a frozen exact prefix (freeze_prefix) --------
    # ``p`` counts the leading entries of ``yt`` that are final. Indices are
    # global time indices, so the mesh backend sees one consistent prefix.
    nsamples = yinit_guess.shape[0]
    if scan_backend == "mesh":
        t_offset = jax.lax.axis_index("seq").astype(jnp.int32) * nsamples
        t_total = nsamples * scan_num_devices
    else:
        t_offset = 0
        t_total = nsamples
    t_global = t_offset + jnp.arange(nsamples, dtype=jnp.int32)

    def iter_func_frozen(carry):
        err, yt, iiter, p = carry
        gmat, fs, y_shifted = _linearise(yt)
        rhs = _rhs(gmat, fs, y_shifted)

        # First unfrozen state whose fixed-point residual exceeds tol (NaN
        # counts as unconverged). All states before it are converged, and
        # fs at that index is exact because its predecessor is.
        resid = jnp.max(jnp.abs(yt - fs), axis=-1)
        bad = jnp.logical_and(t_global >= p, jnp.logical_not(resid <= tol))
        q = jnp.min(jnp.where(bad, t_global, t_total)).astype(jnp.int32)
        if scan_backend == "mesh":
            q = jax.lax.pmin(q, "seq")
        p_new = jnp.minimum(q + 1, t_total).astype(jnp.int32)

        # Frozen states become constant scan elements (A=0, b=value). The
        # scan then reproduces them exactly, and round-off from y0 cannot
        # reach the unfrozen suffix.
        frozen = t_global < p_new
        frozen_vals = jnp.where((t_global < q)[:, None], yt, fs)
        gmask = frozen[:, None] if quasi else frozen[:, None, None]
        gmat = jnp.where(gmask, jnp.zeros_like(gmat), gmat)
        rhs = jnp.where(frozen[:, None], frozen_vals, rhs)

        yt_next = _sanitise(solve_fn(gmat, rhs, y0))
        yt_next = jnp.where(frozen[:, None], frozen_vals, yt_next)
        return _max_change(yt_next, yt), yt_next, iiter + 1, p_new

    def cond_func_frozen(carry):
        # max_iter is not used: p grows by at least one state per iteration,
        # so the loop ends after at most t_total iterations.
        err, _, _, p = carry
        return jnp.logical_and(err > tol, p < t_total)

    # -- run --------------------------------------------------------------
    err = jnp.array(1e10, dtype=dtype)
    iiter = jnp.array(0, dtype=jnp.int32)
    if freeze_prefix:
        p0 = jnp.array(0, dtype=jnp.int32)
        _, yt, samp_iters, _ = jax.lax.while_loop(
            cond_func_frozen, iter_func_frozen, (err, yinit_guess, iiter, p0)
        )
    else:
        _, yt, samp_iters = jax.lax.while_loop(
            cond_func, iter_func, (err, yinit_guess, iiter)
        )

    # gmat is intentionally not carried through the loop: custom Jacobians may
    # already be seq-varying, while a zeros init is not, and pcast(varying ->
    # varying) is illegal. Recompute the final Jacobian once after convergence.
    gmat_final, _, _ = _linearise(yt)
    if scan_backend == "mesh":
        # Force seq VMA even when jac_func ignores the trajectory.
        vma_anchor = jnp.sum(0 * yt, axis=-1)
        while vma_anchor.ndim < gmat_final.ndim:
            vma_anchor = vma_anchor[..., None]
        gmat_final = gmat_final + vma_anchor

    return yt, gmat_final, samp_iters
