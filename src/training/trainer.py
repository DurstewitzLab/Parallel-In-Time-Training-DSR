"""Training logic and trainer class for SSM (ssm_parallel) method."""

from collections import OrderedDict

from omegaconf import DictConfig

import equinox as eqx
import jax.nn as jnn
import numpy as np

from ..data import TimeSeriesDataset
from ..evaluation.predictions import get_predictions_with_latent

from .base_trainer import BaseTrainer
from .helpers import (
    grad_global_norm,
    normalize_recon_loss,
    resolve_warmup_steps,
    split_regularizers,
)
from .loss import compute_loss
from .regularization import create_regularizers


class Trainer(BaseTrainer):
    """Trainer for SSM training (recurrent + obs, associative scan)."""

    def __init__(
        self,
        model: eqx.Module,
        dataset: TimeSeriesDataset,
        config: DictConfig,
        run_id: str,
        seed: int,
    ):
        super().__init__(model, dataset, config, run_id, seed)

        self.loss_config_dict = {
            "warmup_steps": resolve_warmup_steps(config, for_eval=False),
            "recon_loss": normalize_recon_loss(
                config.training.get("recon_loss", "mse")
            ),
        }
        self.regularizers, self.state_regularizers = split_regularizers(
            create_regularizers(config)
        )

        self.optimizer = self._create_optimizer(config.training)
        trainable_params, _ = eqx.partition(model, eqx.is_inexact_array)
        self.opt_state = self.optimizer.init(trainable_params)

    @eqx.filter_jit(donate="none")
    def _forward_backward(self, model, seq, loss_kwargs=None, s_seq=None):
        """Forward + backward only; returns (loss, grads, aux_metrics). loss_kwargs ignored (used by GTF trainers)."""
        if self._collect_loss_terms:
            (loss, aux_metrics), grads = eqx.filter_value_and_grad(
                compute_loss, has_aux=True
            )(
                model,
                seq,
                self.loss_config_dict,
                self.regularizers,
                self.state_regularizers,
                s_seq=s_seq,
                return_aux=True,
            )
            return loss, grads, aux_metrics
        loss, grads = eqx.filter_value_and_grad(compute_loss)(
            model,
            seq,
            self.loss_config_dict,
            self.regularizers,
            self.state_regularizers,
            s_seq=s_seq,
        )
        return loss, grads, {}

    @eqx.filter_jit
    def _apply_updates(self, model, opt_state, grads):
        """Apply optimizer updates; returns (model, opt_state)."""
        trainable_params, static_parts = eqx.partition(model, eqx.is_inexact_array)
        updates, opt_state = self.optimizer.update(grads, opt_state)
        trainable_params = eqx.apply_updates(trainable_params, updates)
        model = eqx.combine(trainable_params, static_parts)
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
        """Single training step. loss_kwargs ignored (used by GTF trainers)."""
        del traj_indices, start_indices
        loss, grads, aux_metrics = self._forward_backward(
            model, seq, loss_kwargs, s_seq=s_seq
        )
        grad_norm = grad_global_norm(grads) if compute_grad_norm else None
        model, opt_state = self._apply_updates(model, opt_state, grads)
        return loss, model, opt_state, aux_metrics, grad_norm

    def _get_eval_predictions(self):
        """Produce (eval_traj_compare, y_pred, z_latent, plot_data) via shared prediction helper."""
        return get_predictions_with_latent(
            self.model,
            self.eval_trajectory,
            self.config,
            eval_externals=self.eval_externals,
        )

    def _get_model_params(self):
        """Extract parameters from SSM model (recurrent + obs)."""
        recurrent = self.model[0]
        obs = self.model[1]
        params = OrderedDict()
        for name in ("A", "U", "C", "h"):
            if hasattr(recurrent, name):
                arr = getattr(recurrent, name)
                if hasattr(arr, "shape") and arr.shape[-1] == 0:
                    continue
                params[name] = np.asarray(arr)
        if hasattr(recurrent, "A"):
            use_tanh = getattr(recurrent, "use_tanh_A", False)
            A_eff = jnn.tanh(recurrent.A) if use_tanh else recurrent.A
            params["A_eff"] = np.asarray(A_eff)
        for name in ("B", "W1", "W2", "h1"):
            if hasattr(obs, name):
                params[name] = np.asarray(getattr(obs, name))
        if hasattr(obs, "B"):
            params["sv(B)"] = np.linalg.svd(np.asarray(obs.B), compute_uv=False)
        return params
