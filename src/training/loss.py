"""Loss function implementations."""

from typing import Dict, Any, List, Optional

import equinox as eqx
import jax
import jax.numpy as jnp

from .helpers import reconstruction_error, split_seq_targets, stack_reg_losses


@eqx.filter_jit
def compute_loss(
    model: eqx.Module,
    seq: jnp.ndarray,
    loss_config: Dict[str, Any],
    regularizers: List[eqx.Module],
    state_regularizers: List[eqx.Module],
    s_seq: Optional[jnp.ndarray] = None,
    return_aux: bool = False,
) -> jnp.ndarray:
    """Compute training loss with class-based regularization.

    Args:
        model: Composed SSM model (Sequential of [recurrent, obs]).
        seq: Observation windows of shape ``(batch_size, T + 1, obs_dim)``.
        loss_config: Dict with at least "warmup_steps" (treated as static by filter_jit).
            Optional ``recon_loss``: ``mse`` (default) or ``mae``.
        regularizers: List of regularizer modules; each is called as reg(model).
                     Empty list = no regularization.
        state_regularizers: List of regularizers called on latent states.
        s_seq: Optional externals of shape ``(batch_size, T + 1, externals_dim)``,
            aligned in time with ``seq``. Sliced to the first ``T`` steps to match
            recurrent inputs ``seq[:, :-1, :]``.

    Returns:
        Scalar loss value (recon + sum of regularizer terms), or ``(loss, aux)`` when
        ``return_aux=True``. ``aux`` contains ``recon_loss``, ``param_reg``, and
        ``state_reg`` arrays.
    """
    x, y, s = split_seq_targets(seq, s_seq)
    recurrent = model[0]
    obs = model[1]
    if s is None:
        z_latent = jax.vmap(recurrent)(x)
    else:
        def _forward(xi, si):
            return recurrent(xi, si)

        z_latent = jax.vmap(_forward)(x, s)
    y_pred = obs(z_latent)

    warmup_steps = loss_config.get("warmup_steps", 0)
    if warmup_steps > 0:
        y_pred = y_pred[:, warmup_steps:, :]
        y = y[:, warmup_steps:, :]
        z_latent = z_latent[:, warmup_steps:, :]
    recon_loss = reconstruction_error(
        y_pred, y, loss_config.get("recon_loss", "mse")
    )

    param_reg = stack_reg_losses(regularizers, model)
    state_reg = stack_reg_losses(state_regularizers, z_latent)
    loss = recon_loss + param_reg.sum() + state_reg.sum()
    if return_aux:
        return loss, {
            "recon_loss": recon_loss,
            "param_reg": param_reg,
            "state_reg": state_reg,
        }
    return loss
