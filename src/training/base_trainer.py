"""Base trainer with shared training loop, evaluation logging, and checkpointing."""

import math
import time
from pathlib import Path
from typing import Any, Dict, Tuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from ..data import TimeSeriesDataset
from ..evaluation.data_loading import (
    load_eval_arrays,
    prepare_eval_arrays,
    resolve_eval_externals_path,
)
from ..evaluation.forecast import windowed_forecast_metrics
from ..evaluation.metrics import evaluate_metrics
from ..evaluation.predictions import WarmupPlotData
from ..metrics import get_metric
from ..utils.logging import TensorBoardLogger
from ..utils.plotting import (
    plot_model_params,
    plot_time_traces,
    plot_trajectories_3d,
    plot_trajectory_traces_overlay,
)
from ..utils.seeds import get_prng_key
from ..utils.storage import save_best_checkpoint, save_checkpoint
from .helpers import (
    DEFAULT_EVAL_EVERY,
    DEFAULT_FORECAST_METRICS,
    DEFAULT_METRICS,
    collect_shplrnn_params,
    regularizer_names,
)


def _all_improved(
    current: Dict[str, float],
    bests: Dict[str, float],
    mode: str,
) -> bool:
    """Return True if every metric in current strictly improves over its personal best.

    A metric with no previous best (not yet in bests) is always considered an improvement.

    Non-finite values (NaN, inf) in ``current`` never count as an improvement: plain
    ``>=`` / ``<=`` comparisons with NaN are always false in Python, which would
    otherwise let a step where metrics become NaN incorrectly pass as "improved".
    """
    if not all(math.isfinite(v) for v in current.values()):
        return False
    for name, val in current.items():
        if name in bests:
            if mode == "min" and val >= bests[name]:
                return False
            if mode == "max" and val <= bests[name]:
                return False
    return True


class TrainingDiverged(RuntimeError):
    """Raised when the training loss exceeds the divergence threshold.

    Distinct from generic RuntimeError so callers (e.g. hyperparameter search)
    can treat divergence as a bad-parameter outcome without masking real
    runtime failures (CUDA/XLA errors, OOM, ...).
    """


class SlowNewtonAbort(RuntimeError):
    """Raised when mean DEER Newton iterations exceed ``training.abort.max_newton_iters``.

    Distinct from generic failures so ``train.py`` and ``grid_search.py`` can
    stop a slow run without treating it as a crash.
    """


class BaseTrainer:
    """Base trainer: shared init (eval data, dirs, logger, metrics), train loop, eval logging."""

    def __init__(
        self,
        model: eqx.Module,
        dataset: TimeSeriesDataset,
        config: DictConfig,
        run_id: str,
        seed: int,
    ):
        """Initialize base trainer. Subclasses must set self.optimizer and self.opt_state after super().__init__."""
        self.model = model
        self.dataset = dataset
        self.config = config
        self.run_id = run_id
        self.seed = seed

        data_cfg = config.get("data", {})
        eval_path = data_cfg.get("eval_path")
        eval_externals_path = data_cfg.get("eval_externals_path")
        if eval_path:
            # Same rule as evaluate.py: data.eval_externals_path, or the training
            # externals when eval_path is the training data file.
            self.eval_trajectory, self.eval_externals = load_eval_arrays(
                config,
                eval_path,
                resolve_eval_externals_path(config, eval_path),
            )
        elif eval_externals_path:
            # Reload the unbatched training data so its 2D/3D convention
            # matches a separately configured eval-externals file.
            self.eval_trajectory, self.eval_externals = load_eval_arrays(
                config,
                data_cfg.get("path"),
                eval_externals_path,
            )
        else:
            # With no separate eval dataset, mirror the in-memory training
            # trajectory and externals selected by data.eval_traj_index.
            self.eval_trajectory, self.eval_externals = prepare_eval_arrays(
                config,
                np.asarray(dataset.data),
                (
                    np.asarray(dataset.externals)
                    if getattr(dataset, "externals", None) is not None
                    else None
                ),
            )

        self.output_dir = Path(config.output_dir) / run_id
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.log_dir = self.output_dir / "logs"

        # Save config once at start of training so run is self-contained for evaluation
        self.output_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(config, self.output_dir / "config.yaml")

        self.logger = TensorBoardLogger(str(self.log_dir))
        self._param_reg_names, self._state_reg_names = regularizer_names(config)
        self._collect_loss_terms = bool(
            config.get("logging", {}).get("log_loss_terms", False)
        )
        self._log_grad_norm = bool(
            config.get("logging", {}).get("log_grad_norm", True)
        )
        self._grad_clip_norm: float | None = None

        self.metric_fns = (
            {
                name: get_metric(name)
                for name in config.training.get("metrics", DEFAULT_METRICS)
            }
            if config.training.get("metrics", DEFAULT_METRICS)
            else {}
        )
        metric_kwargs_cfg = config.training.get("metric_kwargs", {})
        if metric_kwargs_cfg is None:
            self.metric_kwargs_by_name: Dict[str, Dict[str, Any]] = {}
        elif OmegaConf.is_config(metric_kwargs_cfg):
            self.metric_kwargs_by_name = OmegaConf.to_container(
                metric_kwargs_cfg, resolve=True
            )
        else:
            # Default from .get(..., {}) is a plain dict; to_container rejects non-OmegaConf nodes.
            self.metric_kwargs_by_name = dict(metric_kwargs_cfg)

        # Separate streams for batch sampling and Monte-Carlo metrics, distinct
        # from the model initialization key (PRNGKey(seed), set by the caller).
        root_key = get_prng_key(seed)
        self.data_key = jax.random.fold_in(root_key, 1)
        self.key = jax.random.fold_in(root_key, 2)

        self.step = 0
        self._best_metric_values: Dict[str, float] = {}

        abort_cfg = config.training.get("abort") or {}
        self._newton_abort_enabled = bool(abort_cfg.get("enabled", False))
        max_newton_iters = abort_cfg.get("max_newton_iters", None)
        self._newton_abort_max = (
            None if max_newton_iters is None else float(max_newton_iters)
        )
        self._newton_abort_warmup = int(abort_cfg.get("warmup_steps", 0) or 0)

    def _create_optimizer(self, training_config: DictConfig):
        """Create the RAdam optimizer with optional cosine schedule and gradient clipping."""
        lr = training_config.learning_rate
        num_steps = training_config.num_steps

        scheduler_cfg = training_config.get("scheduler", None)
        if scheduler_cfg and scheduler_cfg.get("type") == "cosine":
            end_lr = scheduler_cfg.get("end_lr", 1e-5)
            decay_fraction = scheduler_cfg.get("decay_fraction", 0.9)
            # Optax requires decay_steps >= 1; tiny num_steps (e.g. smoke tests) can yield 0.
            decay_steps = max(1, min(int(num_steps * decay_fraction), num_steps))
            lr_schedule = optax.join_schedules(
                schedules=[
                    optax.cosine_decay_schedule(
                        init_value=lr, decay_steps=decay_steps, alpha=end_lr / lr
                    ),
                    optax.constant_schedule(end_lr),
                ],
                boundaries=[decay_steps],
            )
        else:
            lr_schedule = lr

        self.lr_schedule = lr_schedule

        base_optimizer = optax.radam(learning_rate=lr_schedule)

        clip_norm = training_config.get("grad_clip_norm", None)
        if clip_norm is not None:
            clip_norm = float(clip_norm)
            if clip_norm <= 0:
                raise ValueError(
                    f"training.grad_clip_norm must be positive, got {clip_norm}"
                )
            self._grad_clip_norm = clip_norm
            return optax.chain(
                optax.clip_by_global_norm(clip_norm), base_optimizer
            )
        self._grad_clip_norm = None
        return base_optimizer

    def _get_loss_kwargs_for_step(self, step: int, model, seq, s_seq=None):
        """Return optional loss kwargs for this step. Default None.

        Subclasses that use external inputs should accept and forward ``s_seq``.
        """
        return None

    def _augment_loss_kwargs(
        self, loss_kwargs, seq, traj_indices, start_indices, s_seq=None
    ):
        """Optionally enrich loss kwargs (e.g. latent warm-start). Default no-op."""
        return loss_kwargs

    def _after_train_step(self, aux_metrics, traj_indices, start_indices):
        """Hook after each train step (e.g. update latent buffer). Default no-op."""
        return None

    def _get_eval_predictions(
        self,
    ) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, WarmupPlotData]:
        """Return (eval_traj_compare, y_pred, z_latent, plot_data) for eval. Subclasses implement."""
        raise NotImplementedError

    def _get_model_params(self) -> Dict[str, np.ndarray]:
        """Extract named model parameters for visualization.

        Tries shPLRNN attributes (A, W1, h1, W2, h2).
        Override in subclasses for non-standard model layouts (e.g. SSM).
        """
        return collect_shplrnn_params(self.model)

    def _log_model_diagnostics(self, step: int) -> None:
        """Log model-specific scalar diagnostics during training."""

    def _eval_metrics(self, step: int) -> Dict[str, float]:
        """Run evaluation: log metrics, 3D plot, latent time traces, and model parameters.

        Returns:
            Dict mapping metric name to scalar value for all computed metrics.
        """
        if not self.metric_fns:
            return {}

        eval_traj_compare, y_pred, z_latent, plot_data = self._get_eval_predictions()

        metric_values, self.key = evaluate_metrics(
            eval_traj_compare,
            y_pred,
            metric_names=list(self.metric_fns.keys()),
            metric_kwargs_by_name=self.metric_kwargs_by_name,
            key=self.key,
        )
        for name, value in metric_values.items():
            self.logger.log_scalar(f"metrics/{name}", value, step)
            self.logger.flush()

        warmup_steps = plot_data.warmup_steps
        gt_full = np.asarray(self.eval_trajectory)
        if warmup_steps > 0:
            # Warmup state i predicts eval[i + 1], and the last one is the first
            # generated state. Shift by one step (no prediction for eval[0]).
            y_warm = np.asarray(plot_data.y_pred_warmup)
            z_warm = np.asarray(plot_data.z_warmup)
            y_pred_full = np.concatenate(
                [np.full_like(y_warm[:1], np.nan), y_warm[:-1], np.asarray(y_pred)],
                axis=0,
            )
            z_full = np.concatenate(
                [np.full_like(z_warm[:1], np.nan), z_warm[:-1], np.asarray(z_latent)],
                axis=0,
            )
        else:
            y_pred_full = np.asarray(y_pred)
            z_full = np.asarray(z_latent)

        if y_pred_full.shape[0] != gt_full.shape[0]:
            raise ValueError(
                f"Full prediction length {y_pred_full.shape[0]} must match "
                f"eval trajectory length {gt_full.shape[0]} "
                f"(warmup_steps={warmup_steps})."
            )
        if z_full.shape[0] != gt_full.shape[0]:
            raise ValueError(
                f"Full latent length {z_full.shape[0]} must match "
                f"eval trajectory length {gt_full.shape[0]} "
                f"(warmup_steps={warmup_steps})."
            )

        fig = plot_trajectories_3d(gt_full, y_pred_full, warmup_steps=warmup_steps)
        if fig is not None:
            self.logger.log_figure("trajectories/3d_comparison", fig, step)

        fig_overlay = plot_trajectory_traces_overlay(
            gt_full, y_pred_full, warmup_steps=warmup_steps
        )
        self.logger.log_figure("trajectories/1d_overlay", fig_overlay, step)

        fig_traces = plot_time_traces(z_full, warmup_steps=warmup_steps)
        self.logger.log_figure("trajectories/time_traces", fig_traces, step)

        params = self._get_model_params()
        if params:
            hlines = {"A_eff": 1.0, "sv(B)": 1.0}
            fig_params = plot_model_params(params, hlines=hlines)
            self.logger.log_figure("parameters/model_params", fig_params, step)

        forecast_cfg = self.config.training.get(
            "forecast_metrics", DEFAULT_FORECAST_METRICS
        )
        if forecast_cfg is not None:
            fc_results = windowed_forecast_metrics(
                self.model,
                self.eval_trajectory,
                self.config,
                forecast_horizon=int(forecast_cfg.get("forecast_horizon", 200)),
                n_windows=int(forecast_cfg.get("n_windows", 10)),
                eval_externals=self.eval_externals,
            )
            w_rmses = fc_results["window_rmses"]

            self.logger.log_scalar(
                "metrics/forecast_rmse_mean", fc_results["rmse_mean"], step
            )
            self.logger.log_scalar(
                "metrics/forecast_rmse_std", float(np.std(w_rmses)), step
            )

        self.logger.flush()

        return metric_values

    def train(self) -> None:
        """Single training loop: sample, _train_step, log train scalars, eval, checkpoint."""
        wall_clock_start = time.perf_counter()
        num_steps = self.config.training.num_steps
        log_every = self.config.logging.log_every
        eval_every = self.config.training.get("eval_every", DEFAULT_EVAL_EVERY)
        save_every = self.config.checkpoint.save_every
        keep_last_n = self.config.checkpoint.keep_last_n
        ckpt_cfg = self.config.checkpoint
        save_final = ckpt_cfg.get("save_final", True)
        save_best = ckpt_cfg.get("save_best", False)
        best_metrics_cfg = ckpt_cfg.get("best_metrics", None)
        best_metrics: list = list(best_metrics_cfg) if best_metrics_cfg else list(self.metric_fns.keys())
        best_metrics_mode: str = ckpt_cfg.get("best_metrics_mode", "min")
        measure_step_time = self.config.training.get("measure_step_time", False)
        measure_wall_clock_time = self.config.training.get(
            "measure_wall_clock_time", False
        )
        step_times = [] if measure_step_time else None
        save_loss = self.config.logging.get("save_loss", False)
        loss_log = [] if save_loss else None
        save_newton_iters = self.config.logging.get("save_newton_iters", False)
        newton_iters_log = [] if save_newton_iters else None
        newton_iters_warmup_log = None
        newton_iters_prediction_log = None
        save_grad_norm = self.config.logging.get("save_grad_norm", False)
        grad_norm_log = [] if save_grad_norm else None

        pbar = tqdm(range(num_steps), desc=f"Training {self.run_id}", unit="step")

        # Logs and timings are written even if training stops early
        # (divergence, slow-Newton abort, errors).
        try:
            for step in pbar:
                should_log_step = step % log_every == 0
                compute_grad_norm = self._log_grad_norm and should_log_step
                self.data_key, batch = self.dataset.sample_batch(self.data_key)
                if len(batch) == 4:
                    seq, s_seq, traj_indices, start_indices = batch
                elif len(batch) == 3:
                    seq, traj_indices, start_indices = batch
                    s_seq = None
                else:
                    raise ValueError(
                        f"Unexpected sample_batch return length {len(batch)}; "
                        "expected 3 (no externals) or 4 (with externals)."
                    )

                loss_kwargs = self._get_loss_kwargs_for_step(
                    step, self.model, seq, s_seq=s_seq
                )
                loss_kwargs = self._augment_loss_kwargs(
                    loss_kwargs, seq, traj_indices, start_indices, s_seq=s_seq
                )
                # Read alpha for logging before the train step.
                need_alpha_log = (
                    should_log_step
                    and isinstance(loss_kwargs, dict)
                    and "alpha" in loss_kwargs
                )
                alpha_val_for_log = (
                    float(jnp.asarray(loss_kwargs["alpha"])) if need_alpha_log else None
                )

                if measure_step_time:
                    t0 = time.perf_counter()
                loss, self.model, self.opt_state, aux_metrics, grad_norm = (
                    self._train_step(
                        self.model,
                        self.opt_state,
                        self.data_key,
                        seq,
                        loss_kwargs=loss_kwargs,
                        s_seq=s_seq,
                        compute_grad_norm=compute_grad_norm,
                        traj_indices=traj_indices,
                        start_indices=start_indices,
                    )
                )
                if measure_step_time:
                    # Wait for the full step, including the parameter update.
                    jax.block_until_ready((loss, self.model, self.opt_state))
                    step_times.append(time.perf_counter() - t0)
                self._after_train_step(aux_metrics, traj_indices, start_indices)

                self.step = step + 1

                if should_log_step:
                    loss_val = float(jnp.asarray(loss))
                    if not math.isfinite(loss_val) or loss_val > 100.0:
                        raise TrainingDiverged(
                            f"Training diverged at step {step}: "
                            f"loss={loss_val:.4f} is non-finite or > 100"
                        )
                    if loss_log is not None:
                        loss_log.append(loss_val)
                    self.logger.log_scalar("train/loss", loss_val, step)
                    lr_val = (
                        self.lr_schedule(step)
                        if callable(self.lr_schedule)
                        else self.lr_schedule
                    )
                    self.logger.log_scalar("train/learning_rate", float(lr_val), step)
                    postfix = {"loss": f"{loss_val:.6f}"}
                    if grad_norm is not None:
                        grad_norm_val = float(jnp.asarray(grad_norm))
                        self.logger.log_scalar("train/grad_norm", grad_norm_val, step)
                        if grad_norm_log is not None:
                            grad_norm_log.append(grad_norm_val)
                    if alpha_val_for_log is not None:
                        self.logger.log_scalar("train/alpha", alpha_val_for_log, step)
                        postfix["alpha"] = f"{alpha_val_for_log:.4f}"
                    if isinstance(aux_metrics, dict):
                        if self._collect_loss_terms and "recon_loss" in aux_metrics:
                            recon_val = float(jnp.asarray(aux_metrics["recon_loss"]))
                            self.logger.log_scalar("train/recon_loss", recon_val, step)
                        if self._collect_loss_terms and "param_reg" in aux_metrics:
                            for name, val in zip(
                                self._param_reg_names, aux_metrics["param_reg"]
                            ):
                                self.logger.log_scalar(
                                    f"train/reg/{name}", float(jnp.asarray(val)), step
                                )
                        if self._collect_loss_terms and "state_reg" in aux_metrics:
                            for name, val in zip(
                                self._state_reg_names, aux_metrics["state_reg"]
                            ):
                                self.logger.log_scalar(
                                    f"train/state_reg/{name}",
                                    float(jnp.asarray(val)),
                                    step,
                                )
                        if (
                            "newton_iters" in aux_metrics
                            and self.config.get("logging", {}).get("log_newton_iters", False)
                        ):
                            ni = float(jnp.asarray(aux_metrics["newton_iters"]))
                            self.logger.log_scalar("train/newton_iters", ni, step)
                            if newton_iters_log is not None:
                                newton_iters_log.append(ni)
                            postfix["newton"] = f"{ni:.2f}"
                        if (
                            self._newton_abort_enabled
                            and self._newton_abort_max is not None
                            and (step + 1) > self._newton_abort_warmup
                            and "newton_iters" in aux_metrics
                        ):
                            ni_abort = float(jnp.asarray(aux_metrics["newton_iters"]))
                            if ni_abort > self._newton_abort_max:
                                raise SlowNewtonAbort(
                                    f"newton_iters={ni_abort:.4g} exceeded "
                                    f"max_newton_iters={self._newton_abort_max:g} "
                                    f"at step {step + 1}"
                                )
                        if "newton_iters_warmup" in aux_metrics:
                            warmup_iters = float(jnp.asarray(aux_metrics["newton_iters_warmup"]))
                            self.logger.log_scalar("train/newton_iters_warmup", warmup_iters, step)
                            if save_newton_iters:
                                if newton_iters_warmup_log is None:
                                    newton_iters_warmup_log = []
                                newton_iters_warmup_log.append(warmup_iters)
                            postfix["newton_warmup"] = f"{warmup_iters:.2f}"
                        if "newton_iters_prediction" in aux_metrics:
                            pred_iters = float(
                                jnp.asarray(aux_metrics["newton_iters_prediction"])
                            )
                            self.logger.log_scalar(
                                "train/newton_iters_prediction", pred_iters, step
                            )
                            if save_newton_iters:
                                if newton_iters_prediction_log is None:
                                    newton_iters_prediction_log = []
                                newton_iters_prediction_log.append(pred_iters)
                            postfix["newton_pred"] = f"{pred_iters:.2f}"
                    self._log_model_diagnostics(step)
                    pbar.set_postfix(postfix)

                if eval_every and (step + 1) % eval_every == 0:
                    metric_values = self._eval_metrics(step + 1)
                    if save_best and metric_values and best_metrics:
                        tracked = {k: metric_values[k] for k in best_metrics if k in metric_values}
                        if len(tracked) == len(best_metrics) and _all_improved(
                            tracked, self._best_metric_values, best_metrics_mode
                        ):
                            self._best_metric_values.update(tracked)
                            save_best_checkpoint(
                                self.model,
                                self.opt_state,
                                step + 1,
                                tracked,
                                self.checkpoint_dir,
                            )
                            for name, val in tracked.items():
                                self.logger.log_scalar(f"checkpoint/best_{name}", val, step + 1)
                            self.logger.flush()

                if (step + 1) % save_every == 0:
                    save_checkpoint(
                        self.model,
                        self.opt_state,
                        step + 1,
                        self.checkpoint_dir,
                        keep_last_n=keep_last_n,
                    )

            if save_final:
                save_checkpoint(
                    self.model,
                    self.opt_state,
                    num_steps,
                    self.checkpoint_dir,
                    keep_last_n=keep_last_n,
                )

        finally:
            if loss_log is not None:
                np.save(self.output_dir / "loss_log.npy", np.array(loss_log, dtype=np.float64))
            if grad_norm_log is not None:
                np.save(
                    self.output_dir / "grad_norm_log.npy",
                    np.array(grad_norm_log, dtype=np.float64),
                )
            if newton_iters_log is not None:
                np.save(
                    self.output_dir / "newton_iters_log.npy",
                    np.array(newton_iters_log, dtype=np.float64),
                )
            if newton_iters_warmup_log:
                np.save(
                    self.output_dir / "newton_iters_warmup_log.npy",
                    np.array(newton_iters_warmup_log, dtype=np.float64),
                )
            if newton_iters_prediction_log:
                np.save(
                    self.output_dir / "newton_iters_prediction_log.npy",
                    np.array(newton_iters_prediction_log, dtype=np.float64),
                )

            if step_times is not None:
                arr = np.array(step_times, dtype=np.float64)
                np.save(self.output_dir / "step_times.npy", arr)
                # The first step includes JIT compilation; leave it out of the stats.
                timed = arr[1:] if arr.size > 1 else arr
                mean_t, var_t = float(timed.mean()), float(timed.var())
                self.logger.log_scalar("timing/step_time_mean_sec", mean_t, num_steps)
                self.logger.log_scalar("timing/step_time_var_sec2", var_t, num_steps)

            if measure_wall_clock_time:
                elapsed_seconds = time.perf_counter() - wall_clock_start
                np.save(
                    self.output_dir / "training_wall_clock_time_sec.npy",
                    np.array(elapsed_seconds, dtype=np.float64),
                )
                self.logger.log_scalar(
                    "timing/training_wall_clock_sec", elapsed_seconds, num_steps
                )
                self.logger.flush()
                print(f"Training wall-clock time: {elapsed_seconds:.3f} s")

            self.logger.close()
            pbar.close()
