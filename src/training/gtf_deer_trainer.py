"""GTF+DEER trainer using parallel Newton solver.

Provides GTFDEERTrainer, which extends GTFTrainer to use the DEER parallel
solver instead of sequential scan.
"""

from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import DictConfig

from ..evaluation.jacobian_spectrum import (
    jacobian_spectrum_on_trajectory,
    plot_sv_dropoff,
)
from ..evaluation.predictions import (
    deer_solve_kwargs_from_config,
    get_gtf_deer_forced_predictions,
)
from ..solvers.gtf import gtf_deer_solve
from .gtf_deer_loss import GTFDEERLoss, create_gtf_deer_loss
from .gtf_trainer import GTFTrainer
from .helpers import (
    grad_global_norm,
    obs_forcing_kwargs,
    split_seq_targets,
    unpack_gtf_model,
)


@partial(jax.jit, static_argnames=("T",))
def slice_latent_windows(buffer, traj_indices, start_indices, T: int):
    """Gather ``(B, T, M)`` Newton guesses from ``buffer[traj, start+1:start+1+T]``."""

    def one(traj, start):
        return jax.lax.dynamic_slice(
            buffer,
            (traj, start + 1, 0),
            (1, T, buffer.shape[-1]),
        )[0]

    return jax.vmap(one)(traj_indices, start_indices)


@jax.jit
def scatter_update_latent_buffer(buffer, traj_indices, start_indices, states):
    """Write ``states`` ``(B, T, M)`` into ``buffer[traj, start+1:start+1+T]``."""

    def body(i, buf):
        return jax.lax.dynamic_update_slice(
            buf,
            states[i][None, :, :],
            (traj_indices[i], start_indices[i] + 1, 0),
        )

    return jax.lax.fori_loop(0, states.shape[0], body, buffer)


class GTFDEERTrainer(GTFTrainer):
    """Trainer for GTF+DEER training with parallel Newton solver.

    Extends GTFTrainer by:
    - Using GTFDEERLoss instead of GTFLoss
    - Adding DEER-specific config (targets_as_init, custom jacobian, quasi)
    - Optional full-trajectory latent buffer for Newton warm-start
    - Logging the Newton iterations of a forced GTF-DEER solve on a fixed
      training window at each evaluation
    """

    def __init__(self, model, dataset, config, run_id, seed):
        super().__init__(model, dataset, config, run_id, seed)
        self._eval_method = "gtf_deer"
        self._forced_window, self._forced_externals = self._sample_fixed_forced_window(
            seed
        )

        deer_cfg = config.training.get("deer", {})
        self._latent_warmstart = bool(deer_cfg.get("latent_warmstart", False))
        self._latent_buffer = None
        if self._latent_warmstart:
            # Need states in aux every step for buffer write-back.
            self._collect_newton_aux = True
            self._latent_buffer = self._init_latent_buffer(model, dataset)

    def _init_latent_buffer(self, model, dataset):
        """Project full training data into latent space (targets_as_init globally)."""
        _, obs_model = unpack_gtf_model(model)
        B_pinv = obs_forcing_kwargs(obs_model)["B_pinv"]
        return dataset.data @ B_pinv.T

    def _sample_fixed_forced_window(self, seed: int):
        """Pick one training window deterministically; does not touch training RNG."""
        ds = self.dataset
        # Dedicated stream from seed so data_key stays untouched.
        key = jax.random.PRNGKey(int(seed) ^ 0xF04CED)
        flat_idx = int(jax.random.randint(key, (), 0, ds.num_windows))
        traj_idx = flat_idx // ds.num_sequences
        start_idx = flat_idx % ds.num_sequences
        end_idx = start_idx + ds.sequence_length + 1
        window = np.asarray(ds.data[traj_idx, start_idx:end_idx])
        externals = None
        if ds.externals is not None:
            externals = np.asarray(ds.externals[traj_idx, start_idx:end_idx])
        return window, externals

    def _create_loss(self, config: DictConfig) -> GTFDEERLoss:
        """Create GTFDEERLoss from config."""
        return create_gtf_deer_loss(config)

    def _augment_loss_kwargs(
        self, loss_kwargs, seq, traj_indices, start_indices, s_seq=None
    ):
        """Warm-start yinit is injected inside the fused train step, not here."""
        del seq, traj_indices, start_indices, s_seq
        return loss_kwargs

    def _after_train_step(self, aux_metrics, traj_indices, start_indices):
        """Buffer write-back happens inside the fused train step when warm-start is on."""
        del aux_metrics, traj_indices, start_indices
        return None

    def _train_step(
        self,
        model,
        opt_state,
        data_key,
        seq,
        loss_kwargs=None,
        s_seq=None,
        compute_grad_norm: bool = False,
        traj_indices=None,
        start_indices=None,
    ):
        """Train step; with latent warm-start, fuse slice → solve → buffer update."""
        if not self._latent_warmstart:
            return super()._train_step(
                model,
                opt_state,
                data_key,
                seq,
                loss_kwargs=loss_kwargs,
                s_seq=s_seq,
                compute_grad_norm=compute_grad_norm,
            )
        if traj_indices is None or start_indices is None:
            raise ValueError(
                "latent_warmstart train step requires traj_indices and start_indices."
            )
        if loss_kwargs is None:
            loss_kwargs = dict(self.loss.loss_fn_kwargs)
        T = int(self.dataset.sequence_length)
        loss, model, opt_state, aux_metrics, grad_norm, buffer = (
            self._fused_warmstart_train_step(
                model,
                opt_state,
                seq,
                loss_kwargs,
                self._latent_buffer,
                traj_indices,
                start_indices,
                s_seq,
                compute_grad_norm,
                T,
            )
        )
        self._latent_buffer = buffer
        return loss, model, opt_state, aux_metrics, grad_norm

    @eqx.filter_jit(donate="none")
    def _fused_warmstart_train_step(
        self,
        model,
        opt_state,
        seq,
        loss_kwargs,
        buffer,
        traj_indices,
        start_indices,
        s_seq,
        compute_grad_norm: bool,
        T: int,
    ):
        """Single JIT: slice yinit → forward/backward → opt update → scatter buffer."""
        yinit = slice_latent_windows(buffer, traj_indices, start_indices, T)
        loss_kwargs = dict(loss_kwargs)
        loss_kwargs["yinit_guess"] = yinit
        loss_kwargs["return_aux"] = True

        (loss, aux_metrics), grads = eqx.filter_value_and_grad(
            self.loss.loss_fn, has_aux=True
        )(
            model,
            self.regularizers,
            self.state_regularizers,
            seq,
            s_seq=s_seq,
            **loss_kwargs,
        )
        grad_norm = (
            grad_global_norm(eqx.partition(grads, self._trainable_filter)[0])
            if compute_grad_norm
            else None
        )
        model, opt_state = self._apply_updates(model, opt_state, grads)
        warmup_steps = int(self.loss.warmup_steps)
        states_to_store = aux_metrics["states"][:, warmup_steps:]
        buffer = scatter_update_latent_buffer(
            buffer,
            traj_indices,
            start_indices + warmup_steps,
            states_to_store,
        )
        return loss, model, opt_state, aux_metrics, grad_norm, buffer

    def _adaptive_probe_states(self, model, seq, s_seq=None):
        """Run a fully forced DEER solve for Jacobian evaluation."""
        _, _, s = split_seq_targets(seq, s_seq)
        rnn, obs_model = self._unpack_model(model)
        stop_gradient = bool(self.loss.stop_gradient_obs_forcing)
        forcing_seq = seq
        solve_kwargs = obs_forcing_kwargs(
            obs_model, stop_gradient=stop_gradient
        )
        solve_kwargs.update(
            alpha=1.0,
            targets_as_init=self.loss.targets_as_init,
            use_custom_jacobian=self.loss.use_custom_jacobian,
            quasi=self.loss.quasi,
            scan_backend=getattr(self.loss, "scan_backend", "local"),
            scan_num_devices=getattr(self.loss, "scan_num_devices", 1),
            freeze_prefix=getattr(self.loss, "freeze_prefix", False),
            tol=getattr(self.loss, "tol", None),
        )

        if s is not None:

            def solve_one(recurrent, data, inputs):
                return gtf_deer_solve(
                    recurrent, data, inputs=inputs, **solve_kwargs
                )[0]

            states = jax.vmap(solve_one, in_axes=(None, 0, 0))(
                rnn, forcing_seq, s
            )
        else:

            def solve_one(recurrent, data):
                return gtf_deer_solve(recurrent, data, **solve_kwargs)[0]

            states = jax.vmap(solve_one, in_axes=(None, 0))(
                rnn, forcing_seq
            )
        return jax.lax.stop_gradient(states)

    def _alpha_at_step(self, step: int) -> float:
        """Alpha used by the just-completed training step (1-based ``step``)."""
        del step
        return float(
            self._current_alpha if self._adaptive_alpha else self.loss.alpha
        )

    def _log_jacobian_spectrum(self, step: int, jac_cfg) -> None:
        """Compute and log singular-value drop-off of cumulative Jacobian products."""
        max_length = jac_cfg.get("max_length", None)
        alpha = self._alpha_at_step(step)
        result = jacobian_spectrum_on_trajectory(
            self.model,
            jnp.asarray(self.eval_trajectory),
            alpha=alpha,
            max_length=max_length,
            externals=self.eval_externals,
            deer_kwargs=deer_solve_kwargs_from_config(self.config),
        )
        fig_bare = plot_sv_dropoff(
            result["sv_bare"], title=f"Bare Jacobian SVs (alpha={alpha:.4f})"
        )
        self.logger.log_figure("jacobian_spectrum/bare", fig_bare, step)
        fig_eff = plot_sv_dropoff(
            result["sv_effective"],
            title=f"Effective Jacobian SVs (alpha={alpha:.4f})",
        )
        self.logger.log_figure("jacobian_spectrum/effective", fig_eff, step)
        self.logger.flush()

    def _log_forced_newton_iters(self, step: int) -> None:
        """Log Newton iterations of a forced GTF-DEER solve on the fixed training window."""
        warmup_steps = int(self.loss.warmup_steps)
        _, _, newton_iters = get_gtf_deer_forced_predictions(
            self.model,
            self._forced_window,
            self.config,
            alpha=self._alpha_at_step(step),
            warmup_steps=warmup_steps,
            externals=self._forced_externals,
        )
        self.logger.log_scalar(
            "eval/forced_newton_iters",
            float(jnp.asarray(newton_iters)),
            step,
        )
        self.logger.flush()

    def _eval_metrics(self, step: int):
        """Run standard eval metrics, then log forced Newton iterations and Jacobian diagnostics."""
        metric_values = super()._eval_metrics(step)
        self._log_forced_newton_iters(step)
        jac_cfg = self.config.training.get("jacobian_spectrum", None)
        if jac_cfg and jac_cfg.get("enabled", False):
            self._log_jacobian_spectrum(step, jac_cfg)
        return metric_values
