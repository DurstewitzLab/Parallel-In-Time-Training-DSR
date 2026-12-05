"""GTF+DEER loss using parallel Newton solver.

Provides GTFDEERLoss, which extends GTFLoss to use the DEER parallel solver
instead of sequential scan.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
from omegaconf import DictConfig

from ..solvers.gtf import gtf_deer_P_matrices, gtf_deer_solve
from .gtf_loss import GTFLoss
from .helpers import (
    DEFAULT_GTF_ALPHA,
    obs_forcing_kwargs,
    resolve_warmup_steps,
    reconstruction_error,
    split_seq_targets,
    stack_reg_losses,
    unpack_gtf_model,
)


def validate_deer_scan_config(config: DictConfig) -> None:
    """Validate user-facing DEER scan settings before JAX compilation."""
    deer_cfg = config.training.get("deer", {})
    backend = deer_cfg.get("scan_backend", "local")
    if backend not in ("local", "distributed"):
        raise ValueError(
            f"Unknown DEER scan backend {backend!r}; expected 'local' or "
            "'distributed'."
        )


@eqx.filter_jit
def compute_gtf_deer_loss(
    params,
    regularizers,
    state_regularizers,
    seq,
    s_seq=None,
    warmup_steps=0,
    stop_gradient_obs_forcing=False,
    recon_loss: str = "mse",
    return_aux=False,
    yinit_guess=None,
    **gtf_deer_kwargs,
):
    """Compute GTF loss using DEER parallel Newton solver.

    Args:
        params: ``(model, obs_model)`` tuple; linear observation forcing uses
            ``obs_model.inverse()`` and ``obs_model.B``.
        regularizers: List of param-level regularizer modules.
        state_regularizers: List of state-level regularizer modules.
        seq: Observation windows of shape ``(B, T + 1, obs_dim)``.
        s_seq: Optional externals of shape ``(B, T + 1, externals_dim)``, aligned
            with ``seq`` in time.
        warmup_steps: Number of initial steps with alpha=1 (remaining steps use
            ``alpha`` from ``gtf_deer_kwargs``). One coupled DEER solve covers
            the full sequence with a per-timestep alpha vector.
        recon_loss: ``mse`` (default) or ``mae`` for the observation residual.
        yinit_guess: Optional Newton trajectory init of shape ``(B, T, M)``.
            When set, overrides ``targets_as_init`` for the solve.
        **gtf_deer_kwargs: Kwargs forwarded to gtf_deer_solve
            (e.g. alpha, targets_as_init, use_custom_jacobian, quasi).

    Returns:
        Scalar loss value, or (loss, aux_metrics) when return_aux=True.
        aux_metrics may contain ``newton_iters``, ``recon_loss``, ``param_reg``,
        ``state_reg``, and ``states`` (stop-gradient).
    """
    y = seq[..., 1:, :]
    _, _, s = split_seq_targets(seq, s_seq)
    model, obs_model = unpack_gtf_model(params)
    obs_kwargs = obs_forcing_kwargs(
        obs_model, stop_gradient=stop_gradient_obs_forcing
    )

    merged_kwargs = {**gtf_deer_kwargs, **obs_kwargs}

    W = warmup_steps
    T = seq.shape[1] - 1
    alpha0 = jnp.asarray(merged_kwargs["alpha"], dtype=float)

    if alpha0.size == 1:
        a_scalar = alpha0.reshape(())
        merged_kwargs["P_t"] = gtf_deer_P_matrices(
            merged_kwargs["B_pinv"],
            merged_kwargs["obs_B"],
            a_scalar,
            T,
            dtype=seq.dtype,
            warmup_steps=W,
        )
        if W > 0:
            merged_kwargs["alpha"] = jnp.concatenate(
                [
                    jnp.ones((W,), dtype=float),
                    jnp.full((T - W,), a_scalar, dtype=float),
                ]
            )
    else:
        if W > 0:
            raise ValueError(
                "compute_gtf_deer_loss: warmup_steps > 0 requires scalar alpha, "
                f"got alpha with shape {alpha0.shape}."
            )
        merged_kwargs["P_t"] = gtf_deer_P_matrices(
            merged_kwargs["B_pinv"],
            merged_kwargs["obs_B"],
            alpha0,
            T,
            dtype=seq.dtype,
            warmup_steps=None,
        )

    forcing_seq = seq

    if yinit_guess is not None:
        # Explicit per-window guess; do not rebuild from observation projections.
        merged_kwargs["targets_as_init"] = False
        yinit_guess = jax.lax.stop_gradient(yinit_guess)

    gtf_deer = partial(gtf_deer_solve, **merged_kwargs)
    if yinit_guess is not None and s is not None:

        def deer_s(m, data_s, ss, y0_guess):
            return gtf_deer(m, data_s, inputs=ss, yinit_guess=y0_guess)

        states, newton_iters = jax.vmap(deer_s, in_axes=(None, 0, 0, 0))(
            model, forcing_seq, s, yinit_guess
        )
    elif yinit_guess is not None:

        def deer_y(m, data_s, y0_guess):
            return gtf_deer(m, data_s, yinit_guess=y0_guess)

        states, newton_iters = jax.vmap(deer_y, in_axes=(None, 0, 0))(
            model, forcing_seq, yinit_guess
        )
    elif s is not None:

        def deer_s(m, data_s, ss):
            return gtf_deer(m, data_s, inputs=ss)

        states, newton_iters = jax.vmap(deer_s, in_axes=(None, 0, 0))(
            model, forcing_seq, s
        )
    else:
        states, newton_iters = jax.vmap(gtf_deer, in_axes=(None, 0))(model, forcing_seq)

    if W > 0:
        y_train = y[:, W:, :]
        states_pred = states[:, W:, :]
    else:
        y_train = y
        states_pred = states

    outputs = obs_model(states_pred)

    l_recon = reconstruction_error(outputs, y_train, recon_loss)
    reg_target = params
    param_reg = stack_reg_losses(regularizers, reg_target)
    state_reg = stack_reg_losses(state_regularizers, states_pred)
    loss = l_recon + param_reg.sum() + state_reg.sum()
    if return_aux:
        aux_metrics = {
            "recon_loss": l_recon,
            "param_reg": param_reg,
            "state_reg": state_reg,
            "newton_iters": jnp.mean(newton_iters.astype(jnp.float32)),
            "states": jax.lax.stop_gradient(states),
        }
        return loss, aux_metrics
    return loss


class GTFDEERLoss(GTFLoss):
    """Configuration and interface for GTF+DEER loss.

    Extends GTFLoss to use the DEER parallel Newton solver and adds
    DEER-specific configuration (targets_as_init, custom jacobian, quasi mode).
    """

    def __init__(
        self,
        alpha: float = 0.5,
        warmup_steps: int = 0,
        targets_as_init: bool = True,
        use_custom_jacobian: bool = False,
        quasi: bool = False,
        scan_backend: str = "local",
        scan_num_devices: int = 1,
        freeze_prefix: bool = False,
        tol=None,
        stop_gradient_obs_forcing: bool = False,
        recon_loss: str = "mse",
    ):
        super().__init__(
            alpha=alpha,
            warmup_steps=warmup_steps,
            stop_gradient_obs_forcing=stop_gradient_obs_forcing,
            recon_loss=recon_loss,
        )
        self.targets_as_init = targets_as_init
        self.use_custom_jacobian = use_custom_jacobian
        self.quasi = quasi
        self.scan_backend = scan_backend
        self.scan_num_devices = scan_num_devices
        self.freeze_prefix = freeze_prefix
        self.tol = None if tol is None else float(tol)

    @property
    def loss_fn(self):
        """Return the JIT-compiled DEER loss function."""
        return compute_gtf_deer_loss

    @property
    def loss_fn_kwargs(self):
        """Return kwargs dict including DEER-specific settings."""
        return {
            "warmup_steps": self.warmup_steps,
            "alpha": self.alpha,
            "targets_as_init": self.targets_as_init,
            "use_custom_jacobian": self.use_custom_jacobian,
            "quasi": self.quasi,
            "scan_backend": self.scan_backend,
            "scan_num_devices": self.scan_num_devices,
            "freeze_prefix": self.freeze_prefix,
            "tol": self.tol,
            "stop_gradient_obs_forcing": self.stop_gradient_obs_forcing,
            "recon_loss": self.recon_loss,
        }


def create_gtf_deer_loss(config: DictConfig) -> GTFDEERLoss:
    """Create the DEER loss used by training."""
    gtf_cfg = config.training.get("gtf", {})
    deer_cfg = config.training.get("deer", {})
    scan_backend = deer_cfg.get("scan_backend", "local")
    configured_devices = config.get("device")
    scan_num_devices = (
        len(configured_devices) if scan_backend == "distributed" else 1
    )
    return GTFDEERLoss(
        alpha=gtf_cfg.get("alpha", DEFAULT_GTF_ALPHA),
        warmup_steps=resolve_warmup_steps(config, for_eval=False),
        targets_as_init=deer_cfg.get("targets_as_init", True),
        use_custom_jacobian=deer_cfg.get("use_custom_jacobian", False),
        quasi=deer_cfg.get("quasi", False),
        scan_backend=scan_backend,
        scan_num_devices=scan_num_devices,
        freeze_prefix=deer_cfg.get("freeze_prefix", False),
        tol=deer_cfg.get("tol", None),
        stop_gradient_obs_forcing=gtf_cfg.get(
            "stop_gradient_obs_forcing", False
        ),
        recon_loss=config.training.get("recon_loss", "mse"),
    )
