"""GTF (Generalized Teacher Forcing) loss using sequential scan.

Provides GTFLoss, the base loss class for GTF training. Uses gtf_seq_solve
as the underlying solver. Subclass and override `loss_fn` / `loss_fn_kwargs`
to change the solver (see GTFDEERLoss).
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp

from ..solvers.gtf import gtf_seq_solve
from .helpers import (
    normalize_recon_loss,
    obs_forcing_kwargs,
    reconstruction_error,
    split_seq_targets,
    stack_reg_losses,
    unpack_gtf_model,
)


@eqx.filter_jit
def compute_gtf_seq_loss(
    params,
    regularizers,
    state_regularizers,
    seq,
    s_seq=None,
    warmup_steps=0,
    stop_gradient_obs_forcing=False,
    recon_loss: str = "mse",
    return_aux=False,
    **gtf_seq_kwargs,
):
    """Compute GTF loss using sequential scan.

    Args:
        params: ``(model, obs_model)`` tuple with LinearObs observation model.
        regularizers: List of param-level regularizer modules.
        state_regularizers: List of state-level regularizer modules.
        seq: Observation windows of shape ``(B, T + 1, obs_dim)``.
        s_seq: Optional externals of shape ``(B, T + 1, externals_dim)``, aligned
            with ``seq`` in time.
        warmup_steps: Number of initial steps forced with alpha=1 (remaining
            steps use ``alpha`` from ``gtf_seq_kwargs``). One sequential solve
            covers the full sequence with a per-timestep alpha vector; warmup
            steps are excluded from the loss.
        recon_loss: ``mse`` (default) or ``mae`` for the observation residual.
        **gtf_seq_kwargs: Kwargs forwarded to gtf_seq_solve (e.g. alpha).

    Returns:
        Scalar loss value, or ``(loss, aux)`` when ``return_aux=True``.
        ``aux`` contains ``recon_loss``, ``param_reg``, and ``state_reg`` arrays.
    """
    x, y, s = split_seq_targets(seq, s_seq)
    model, obs_model = unpack_gtf_model(params)
    obs_kwargs = obs_forcing_kwargs(
        obs_model, stop_gradient=stop_gradient_obs_forcing
    )
    merged_kwargs = {**gtf_seq_kwargs, **obs_kwargs}

    W = warmup_steps
    if W > 0:
        T = x.shape[1]
        alpha0 = jnp.asarray(merged_kwargs["alpha"], dtype=float)
        if alpha0.size != 1:
            raise ValueError(
                "compute_gtf_seq_loss: warmup_steps > 0 requires scalar alpha, "
                f"got alpha with shape {alpha0.shape}."
            )
        merged_kwargs["alpha"] = jnp.concatenate(
            [
                jnp.ones((W,), dtype=float),
                jnp.full((T - W,), alpha0.reshape(()), dtype=float),
            ]
        )

    solve = partial(gtf_seq_solve, **merged_kwargs)
    if s is not None:
        states = jax.vmap(
            lambda m, x_s, s_s: solve(m, x_s, inputs=s_s), in_axes=(None, 0, 0)
        )(model, x, s)
    else:
        states = jax.vmap(solve, in_axes=(None, 0))(model, x)

    states = states[:, W:, :]
    y_train = y[:, W:, :]

    outputs = obs_model(states)
    l_recon = reconstruction_error(outputs, y_train, recon_loss)
    param_reg = stack_reg_losses(regularizers, params)
    state_reg = stack_reg_losses(state_regularizers, states)
    loss = l_recon + param_reg.sum() + state_reg.sum()
    if return_aux:
        return loss, {
            "recon_loss": l_recon,
            "param_reg": param_reg,
            "state_reg": state_reg,
        }
    return loss


class GTFLoss:
    """Configuration and interface for GTF sequential loss.

    Stores GTF hyperparameters and exposes the loss function + kwargs
    for use by the trainer. Subclass to change the solver (see GTFDEERLoss).
    """

    def __init__(
        self,
        alpha: float = 0.5,
        warmup_steps: int = 0,
        stop_gradient_obs_forcing: bool = False,
        recon_loss: str = "mse",
    ):
        self.alpha = alpha
        self.warmup_steps = warmup_steps
        self.stop_gradient_obs_forcing = stop_gradient_obs_forcing
        self.recon_loss = normalize_recon_loss(recon_loss)

    @property
    def loss_fn(self):
        """Return the JIT-compiled loss function."""
        return compute_gtf_seq_loss

    @property
    def loss_fn_kwargs(self):
        """Return kwargs dict to pass to the loss function."""
        return {
            "warmup_steps": self.warmup_steps,
            "alpha": self.alpha,
            "stop_gradient_obs_forcing": self.stop_gradient_obs_forcing,
            "recon_loss": self.recon_loss,
        }
