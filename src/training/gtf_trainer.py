"""GTF (Generalized Teacher Forcing) trainer using sequential scan.

Provides GTFTrainer, the base trainer for GTF-based training of
shPLRNN models. Uses GTFLoss (sequential scan) by default.
Subclass to change the loss/solver (see GTFDEERTrainer).
"""

import equinox as eqx
import jax
import jax.numpy as jnp
from omegaconf import DictConfig

from ..data import TimeSeriesDataset
from ..evaluation.predictions import get_gtf_eval_predictions
from ..solvers.gtf import gtf_seq_solve

from .alpha_estimation import (
    ALPHA_ESTIMATION_METHODS,
    compute_alpha_from_states,
    smooth_adaptive_alpha,
)
from .base_trainer import BaseTrainer
from .gtf_loss import GTFLoss
from .helpers import (
    DEFAULT_GTF_ALPHA,
    collect_shplrnn_params,
    resolve_warmup_steps,
    grad_global_norm,
    gtf_trainable_filter,
    obs_forcing_kwargs,
    split_seq_targets,
    split_regularizers,
    unpack_gtf_model,
)
from .regularization import create_regularizers


_ALPHA_ESTIMATION_SOURCES = frozenset({"fully_forced", "forcing_targets"})


class GTFTrainer(BaseTrainer):
    """Trainer for GTF-based training with sequential scan.

    Uses GTFLoss by default. Subclass and override _create_loss() to
    use a different loss (see GTFDEERTrainer).

    Model is always a (rnn, LinearObs) tuple trained jointly with
    pseudoinverse-based forcing.
    """

    def __init__(
        self,
        model,
        dataset: TimeSeriesDataset,
        config: DictConfig,
        run_id: str,
        seed: int,
    ):
        super().__init__(model, dataset, config, run_id, seed)

        self._eval_method = "gtf"
        gtf_cfg = config.training.get("gtf", {})
        self.loss = self._create_loss(config)
        self._adaptive_alpha = bool(gtf_cfg.get("adaptive_alpha", False))
        self._alpha_estimation_method = str(
            gtf_cfg.get("alpha_estimation_method", "batch_maximum")
        )
        self._alpha_estimation_source = str(
            gtf_cfg.get("alpha_estimation_source", "fully_forced")
        )
        self._alpha_target = gtf_cfg.get("alpha_target", None)
        self._alpha_update_every = int(gtf_cfg.get("alpha_update_every", 5))
        self._alpha_gamma = float(gtf_cfg.get("alpha_gamma", 0.999))
        self._alpha_estimation_subsample = int(
            gtf_cfg.get("alpha_estimation_subsample", 1)
        )
        self._current_alpha = float(self.loss.alpha)
        self._latest_alpha_estimate = None
        self._validate_adaptive_alpha_config()
        self.regularizers, self.state_regularizers = split_regularizers(
            create_regularizers(config)
        )
        self.optimizer = self._create_optimizer(config.training)
        freeze_obs_B = bool(gtf_cfg.get("freeze_obs_B", False))
        self._trainable_filter = gtf_trainable_filter(model, freeze_obs_B=freeze_obs_B)
        trainable_params, _ = eqx.partition(model, self._trainable_filter)
        self.opt_state = self.optimizer.init(trainable_params)
        self._log_newton_iters = bool(config.get("logging", {}).get("log_newton_iters", False))
        # Newton iteration counts are needed for logging and for training.abort.
        self._collect_newton_aux = config.training.get("method", "") == "gtf_deer" and (
            self._log_newton_iters or self._newton_abort_enabled
        )

    def _unpack_model(self, model=None):
        """Return (rnn, obs_model) from model or self.model."""
        if model is None:
            model = self.model
        return unpack_gtf_model(model)

    def _create_loss(self, config: DictConfig) -> GTFLoss:
        """Create the loss instance. Override to change the loss type (e.g. GTFDEERTrainer)."""
        gtf_cfg = config.training.get("gtf", {})
        alpha = gtf_cfg.get("alpha", DEFAULT_GTF_ALPHA)
        warmup_steps = resolve_warmup_steps(config, for_eval=False)
        stop_gradient_obs_forcing = gtf_cfg.get("stop_gradient_obs_forcing", False)
        return GTFLoss(
            alpha=alpha,
            warmup_steps=warmup_steps,
            stop_gradient_obs_forcing=stop_gradient_obs_forcing,
            recon_loss=config.training.get("recon_loss", "mse"),
        )

    def _validate_adaptive_alpha_config(self) -> None:
        if self._alpha_estimation_method not in ALPHA_ESTIMATION_METHODS:
            raise ValueError(
                "training.gtf.alpha_estimation_method must be one of "
                f"{sorted(ALPHA_ESTIMATION_METHODS)}, got "
                f"{self._alpha_estimation_method!r}."
            )
        if self._alpha_estimation_source not in _ALPHA_ESTIMATION_SOURCES:
            raise ValueError(
                "training.gtf.alpha_estimation_source must be one of "
                f"{sorted(_ALPHA_ESTIMATION_SOURCES)}, got "
                f"{self._alpha_estimation_source!r}."
            )
        if self._alpha_update_every < 1:
            raise ValueError(
                "training.gtf.alpha_update_every must be >= 1, got "
                f"{self._alpha_update_every}."
            )
        if not 0.0 <= self._alpha_gamma <= 1.0:
            raise ValueError(
                "training.gtf.alpha_gamma must be in [0, 1], got "
                f"{self._alpha_gamma}."
            )
        if self._alpha_estimation_subsample < 1:
            raise ValueError(
                "training.gtf.alpha_estimation_subsample must be >= 1, got "
                f"{self._alpha_estimation_subsample}."
            )

    def _adaptive_probe_states(self, model, seq, s_seq=None):
        """Run a fully forced sequential solve for Jacobian evaluation."""
        x, _, s = split_seq_targets(seq, s_seq)
        rnn, obs_model = self._unpack_model(model)
        stop_gradient = bool(self.loss.stop_gradient_obs_forcing)
        solve_kwargs = obs_forcing_kwargs(
            obs_model, stop_gradient=stop_gradient
        )
        solve_kwargs["alpha"] = 1.0

        if s is not None:

            def solve_one(recurrent, data, inputs):
                return gtf_seq_solve(
                    recurrent, data, inputs=inputs, **solve_kwargs
                )

            states = jax.vmap(solve_one, in_axes=(None, 0, 0))(
                rnn, x, s
            )
        else:

            def solve_one(recurrent, data):
                return gtf_seq_solve(recurrent, data, **solve_kwargs)

            states = jax.vmap(solve_one, in_axes=(None, 0))(rnn, x)
        return jax.lax.stop_gradient(states)

    def _latent_forcing_targets(self, model, seq):
        """Project observation forcing signals into the recurrent latent space."""
        x, _, _ = split_seq_targets(seq)
        _, obs_model = self._unpack_model(model)
        stop_gradient = bool(self.loss.stop_gradient_obs_forcing)
        B_pinv = obs_forcing_kwargs(
            obs_model, stop_gradient=stop_gradient
        )["B_pinv"]
        targets = x @ B_pinv.T
        return jax.lax.stop_gradient(targets)

    def _estimate_adaptive_alpha(self, model, seq, s_seq=None) -> float:
        if self._alpha_estimation_method == "constant":
            target = (
                self.loss.alpha
                if self._alpha_target is None
                else self._alpha_target
            )
            return float(target)

        rnn, _ = self._unpack_model(model)
        if self._alpha_estimation_source == "forcing_targets":
            states_for_estimation = self._latent_forcing_targets(model, seq)
        else:
            states = self._adaptive_probe_states(model, seq, s_seq=s_seq)
            states_for_estimation = (
                states[:, 1:, :] if states.shape[1] > 1 else states
            )
        estimate = compute_alpha_from_states(
            rnn,
            states_for_estimation,
            method=self._alpha_estimation_method,
            subsample_t=self._alpha_estimation_subsample,
        )
        return float(jnp.asarray(jax.lax.stop_gradient(estimate)))

    def _get_loss_kwargs_for_step(self, step: int, model, seq, s_seq=None):
        """Return loss kwargs, updating adaptive alpha at its configured cadence."""
        kwargs = dict(self.loss.loss_fn_kwargs)
        if self._adaptive_alpha and step % self._alpha_update_every == 0:
            estimate = self._estimate_adaptive_alpha(
                model, seq, s_seq=s_seq
            )
            self._latest_alpha_estimate = estimate
            self._current_alpha = smooth_adaptive_alpha(
                self._current_alpha, estimate, self._alpha_gamma
            )
        alpha = self._current_alpha if self._adaptive_alpha else self.loss.alpha
        # Keep alpha dynamic under filter_jit so updates do not trigger recompilation.
        kwargs["alpha"] = jnp.asarray(alpha, dtype=float)
        return kwargs

    @eqx.filter_jit(donate="none")
    def _forward_backward(self, model, seq, loss_kwargs, s_seq=None):
        """Forward + backward only; returns (loss, grads, aux_metrics)."""
        if self._collect_newton_aux or self._collect_loss_terms:
            loss_kwargs = dict(loss_kwargs)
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
            return loss, grads, aux_metrics
        loss, grads = eqx.filter_value_and_grad(self.loss.loss_fn)(
            model,
            self.regularizers,
            self.state_regularizers,
            seq,
            s_seq=s_seq,
            **loss_kwargs,
        )
        return loss, grads, {}

    @eqx.filter_jit
    def _apply_updates(self, model, opt_state, grads):
        """Apply optimizer updates; returns (model, opt_state)."""
        trainable, frozen = eqx.partition(model, self._trainable_filter)
        trainable_grads, _ = eqx.partition(grads, self._trainable_filter)
        updates, opt_state = self.optimizer.update(trainable_grads, opt_state)
        trainable = eqx.apply_updates(trainable, updates)
        model = eqx.combine(trainable, frozen)
        return model, opt_state

    @eqx.filter_jit(donate="none")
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
        """Single training step. loss_kwargs override default loss kwargs."""
        del traj_indices, start_indices  # used by GTFDEERTrainer warm-start override
        if loss_kwargs is None:
            loss_kwargs = self.loss.loss_fn_kwargs
        loss, grads, aux_metrics = self._forward_backward(
            model, seq, loss_kwargs, s_seq=s_seq
        )
        grad_norm = (
            grad_global_norm(eqx.partition(grads, self._trainable_filter)[0])
            if compute_grad_norm
            else None
        )
        model, opt_state = self._apply_updates(model, opt_state, grads)
        return loss, model, opt_state, aux_metrics, grad_norm

    def _get_eval_predictions(self):
        """Produce (eval_traj_compare, y_pred, z_latent, plot_data) for evaluation."""
        return get_gtf_eval_predictions(
            self.model,
            self.eval_trajectory,
            self.config,
            self._eval_method,
            eval_externals=self.eval_externals,
        )

    def _get_model_params(self):
        """Extract named model parameters for visualization."""
        rnn, obs_model = self._unpack_model()
        return collect_shplrnn_params(rnn, obs_model)
