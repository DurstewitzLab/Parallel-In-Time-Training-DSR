"""Evaluate trained models from single runs or grid searches and report metrics.

The script has no built-in metric settings: metrics and their kwargs must be
passed explicitly. See eval_scripts/eval_*.sh for the per-dataset settings
used in the paper.

Usage:
    uv run python eval_scripts/evaluate.py --results-dir DIR [DIR ...] \
        --metric-names NAME [NAME ...] --generation-multiplier INT \
        [--metric-kwarg METRIC.KEY=VALUE ...] [options]

Required:
    --results-dir PATH ...    Result directories to evaluate. Accepts direct run
                              dirs, run parent dirs, or grid-search roots.
    --metric-names STR ...    Registered metrics to compute (src/metrics).
    --generation-multiplier INT
                              Generate this many times the post-warmup data length
                              before scoring Dstsp on the full generated rollout.

Metric settings:
    --metric-kwarg METRIC.KEY=VALUE
                              Keyword argument for one metric (repeatable). VALUE
                              is parsed as YAML, e.g.
                              state_space_divergence_gmm_with_delays.tau=10.
                              Metric kwargs stored in run configs are ignored.

Defaults read from each run's config:
    --warmup-steps INT        Eval warmup steps for trajectory generation and
                              forecasting (default: training.eval_warmup_steps,
                              falling back to training.gtf.warmup_steps, for
                              gtf/gtf_deer; training.warmup_steps for
                              ssm_parallel).
    --forecast-horizon INT    Forecast horizon (default:
                              training.forecast_metrics.forecast_horizon).
    --n-windows INT           Number of forecast windows (default:
                              training.forecast_metrics.n_windows).
    --eval-data PATH          Eval trajectory .npy (default: data.eval_path,
                              then data.path).
    --eval-externals PATH     Eval externals .npy (default:
                              data.eval_externals_path, or data.externals_path
                              when evaluating data.path).

Other options:
    --settings GLOB ...       Only evaluate settings whose folder name matches one
                              of the patterns, e.g. 'odFO_*' (default: all).
    --device STR              GPU index, MIG instance "X:Y", comma-separated
                              GPUs for distributed DEER, or "cpu" (default:
                              keep the current CUDA_VISIBLE_DEVICES)
    --checkpoint STR          Checkpoint source: latest or best (default: latest)
    --checkpoint-step INT     Use a specific checkpoint step (overrides --checkpoint)
    --no-save-dynamics-plot   Disable per-run generated dynamics plots
    --plot-dim INT            Observation dimension shown in the plot (default: 0)
    --plot-steps INT          Number of generated steps to plot (default: all)
    --trajectory-filename STR Filename for saved full generated trajectory
                              (default: generated_trajectory.npy)
    --num-workers INT         Number of concurrent model evaluations (default: 1)

Precision:
    use_float64 is read from the run configs, so models are evaluated at the
    precision they were trained with. All evaluated runs must agree on it;
    otherwise evaluate them in separate calls (e.g. with --settings). Matmul
    precision is always "highest", which DEER needs to converge.
"""

import argparse
import concurrent.futures
import contextlib
import fnmatch
import inspect
import io
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.utils.device import set_cuda_device, set_cuda_devices  # noqa: E402


def parse_device_arg() -> str | None:
    """Parse device early so CUDA_VISIBLE_DEVICES is set before importing JAX."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--device", type=str, default=None)
    args, _ = p.parse_known_args()
    return args.device


DEVICE = parse_device_arg()
if DEVICE is not None:
    # Same device resolution as training (GPU index, MIG "X:Y", "cpu").
    if "," in DEVICE:
        set_cuda_devices([part for part in DEVICE.split(",") if part])
    else:
        set_cuda_device(DEVICE)
# Avoid each parallel worker reserving most of the visible GPU memory at startup.
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from src.evaluation.load_model import load_model_from_run  # noqa: E402
from src.utils.precision import configure_precision  # noqa: E402
from src.evaluation.data_loading import (  # noqa: E402
    load_eval_arrays,
    resolve_eval_data_path as resolve_shared_eval_data_path,
    resolve_eval_externals_path as resolve_shared_eval_externals_path,
)
from src.evaluation.predictions import get_predictions  # noqa: E402
from src.evaluation.metrics import evaluate_metrics  # noqa: E402
from src.evaluation.forecast import windowed_forecast_metrics  # noqa: E402
from src.metrics import available_metrics, get_metric  # noqa: E402
from src.training.helpers import resolve_warmup_steps  # noqa: E402

SINGLE_RUN_SETTING = "single_run"

METRIC_LABELS = {
    "state_space_divergence_gmm_with_delays": "Dstsp (delays)",
    "state_space_divergence_gmm": "Dstsp",
    "forecast_rmse": "Forecast RMSE",
}

# Short column names used in the saved CSVs.
METRIC_COLUMNS = {
    "state_space_divergence_gmm_with_delays": "dstsp_delays",
    "state_space_divergence_gmm": "dstsp",
    "forecast_rmse": "forecast_rmse",
}

# Six significant digits; NaN (e.g. SEM of a single run) is written as empty.
CSV_FLOAT_FORMAT = "%.6g"

def positive_int(value: str) -> int:
    """Parse a strictly positive integer CLI value."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"expected a positive integer, got {value}")
    return parsed


def parse_metric_kwargs(
    items: list[str] | None, metric_names: list[str]
) -> dict[str, dict]:
    """Parse ``METRIC.KEY=VALUE`` items into per-metric kwargs.

    Values are parsed as YAML scalars (ints, floats, bools, null, strings).
    Raises ValueError for malformed items, metrics not in ``metric_names``,
    and keys that the metric function does not accept.
    """
    kwargs_by_name: dict[str, dict] = {}
    for item in items or []:
        lhs, sep, raw_value = item.partition("=")
        name, dot, key = lhs.partition(".")
        if not sep or not dot or not name or not key:
            raise ValueError(
                f"Malformed --metric-kwarg {item!r}; expected METRIC.KEY=VALUE."
            )
        if name not in metric_names:
            raise ValueError(
                f"--metric-kwarg {item!r} refers to metric {name!r}, which is not "
                f"in --metric-names {metric_names}."
            )
        # The first two parameters are the true and generated trajectories.
        accepted = list(inspect.signature(get_metric(name)).parameters)[2:]
        if key not in accepted:
            raise ValueError(
                f"Metric {name!r} has no keyword {key!r}. Accepted: {accepted}."
            )
        kwargs_by_name.setdefault(name, {})[key] = yaml.safe_load(raw_value)
    return kwargs_by_name


def parse_args(argv: list[str] | None = None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--device",
        type=str,
        default=DEVICE,
        help=(
            'GPU index, MIG instance "X:Y", comma-separated GPUs for distributed '
            'DEER, or "cpu" (default: keep the current CUDA_VISIBLE_DEVICES)'
        ),
    )
    p.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help=(
            "Override eval_warmup_steps and gtf.warmup_steps in config "
            "(default: read from each run config)"
        ),
    )
    p.add_argument(
        "--forecast-horizon",
        type=positive_int,
        default=None,
        help="Forecast horizon (default: training.forecast_metrics in each run config)",
    )
    p.add_argument(
        "--n-windows",
        type=positive_int,
        default=None,
        help="Forecast windows (default: training.forecast_metrics in each run config)",
    )
    p.add_argument(
        "--eval-data",
        type=str,
        default=None,
        help=(
            "Eval trajectory .npy. When omitted, each run uses config.data.eval_path, "
            "then config.data.path."
        ),
    )
    p.add_argument(
        "--eval-externals",
        type=str,
        default=None,
        help=(
            "Eval externals .npy. When omitted, each run uses "
            "config.data.eval_externals_path, or data.externals_path when "
            "evaluating data.path."
        ),
    )
    p.add_argument(
        "--metric-names",
        nargs="+",
        required=True,
        choices=available_metrics(),
        metavar="NAME",
        help=f"Metrics to compute. Available: {', '.join(available_metrics())}",
    )
    p.add_argument(
        "--metric-kwarg",
        action="append",
        default=[],
        metavar="METRIC.KEY=VALUE",
        help=(
            "Keyword argument for one metric (repeatable); VALUE is parsed as "
            "YAML. Metric kwargs stored in run configs are ignored."
        ),
    )
    p.add_argument(
        "--results-dir",
        nargs="+",
        required=True,
        help="Result root directories to evaluate",
    )
    p.add_argument(
        "--settings",
        nargs="+",
        default=None,
        metavar="GLOB",
        help=(
            "Only evaluate settings whose folder name matches one of these glob "
            "patterns (default: all settings)"
        ),
    )
    p.add_argument(
        "--checkpoint",
        type=str,
        choices=["latest", "best"],
        default="latest",
        help="Checkpoint source: latest checkpoint_*.eqx or checkpoints/best_model.eqx",
    )
    p.add_argument(
        "--checkpoint-step",
        type=int,
        default=None,
        help="Use a specific checkpoint step (overrides --checkpoint)",
    )
    p.add_argument(
        "--generation-multiplier",
        type=positive_int,
        required=True,
        help=(
            "Generate this many times the post-warmup eval length. Dstsp metrics "
            "use the full generated rollout; other metrics use the last "
            "post-warmup-sized segment."
        ),
    )
    p.add_argument(
        "--save-dynamics-plot",
        action="store_true",
        default=True,
        help="Save per-run generated-vs-data dynamics plot in each run directory",
    )
    p.add_argument(
        "--no-save-dynamics-plot",
        action="store_false",
        dest="save_dynamics_plot",
        help="Disable per-run generated-vs-data dynamics plot",
    )
    p.add_argument(
        "--plot-dim",
        type=int,
        default=0,
        help="State dimension index to plot for generated dynamics",
    )
    p.add_argument(
        "--plot-steps",
        type=int,
        default=None,
        help="Number of generated time steps to plot (default: all generated steps)",
    )
    p.add_argument(
        "--plot-filename",
        type=str,
        default="generated_dynamics.png",
        help="Filename of saved dynamics plot inside each run directory",
    )
    p.add_argument(
        "--trajectory-filename",
        type=str,
        default="generated_trajectory.npy",
        help="Filename of saved full generated trajectory inside each run directory",
    )
    p.add_argument(
        "--num-workers",
        type=positive_int,
        default=1,
        help=(
            "Number of concurrent model evaluations. Values >1 use spawned "
            "worker processes and can increase GPU/CPU memory use."
        ),
    )
    args = p.parse_args(argv)
    try:
        args.metric_kwargs = parse_metric_kwargs(args.metric_kwarg, args.metric_names)
    except ValueError as exc:
        p.error(str(exc))
    return args


def resolve_forecast_settings(config, args, run_dir: Path) -> tuple[int, int]:
    """Return (forecast_horizon, n_windows) from CLI, else the run config."""
    forecast_cfg = config.get("training", {}).get("forecast_metrics", None) or {}
    horizon = args.forecast_horizon or forecast_cfg.get("forecast_horizon", None)
    n_windows = args.n_windows or forecast_cfg.get("n_windows", None)
    if horizon is None or n_windows is None:
        raise ValueError(
            f"{run_dir}: training.forecast_metrics.forecast_horizon/n_windows not "
            "set in the run config; pass --forecast-horizon and --n-windows."
        )
    return int(horizon), int(n_windows)


def patch_config_warmup(config, warmup_steps: int):
    """Return a new config with eval warmup overridden."""
    cfg = OmegaConf.to_container(config, resolve=True)
    cfg["training"]["eval_warmup_steps"] = warmup_steps
    cfg["training"]["warmup_steps"] = warmup_steps
    if "gtf" in cfg.get("training", {}):
        cfg["training"]["gtf"]["warmup_steps"] = warmup_steps
    return OmegaConf.create(cfg)


def find_checkpoint_path(run_dir: Path, step: int) -> Path:
    ckpt = run_dir / "checkpoints" / f"checkpoint_{step}.eqx"
    if not ckpt.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    return ckpt


def find_best_checkpoint_path(run_dir: Path) -> Path:
    ckpt = run_dir / "checkpoints" / "best_model.eqx"
    if not ckpt.exists():
        raise FileNotFoundError(f"Best checkpoint not found: {ckpt}")
    return ckpt


def resolve_eval_data_path(config, eval_data_override: str | None) -> Path:
    """Resolve the eval trajectory path from CLI override or run config."""
    return resolve_shared_eval_data_path(
        config,
        eval_data_override,
        root=ROOT,
    )


def resolve_eval_externals_path(
    config,
    eval_data_path: Path,
    eval_externals_override: str | None,
) -> Path | None:
    """Resolve optional eval externals from CLI or run config."""
    return resolve_shared_eval_externals_path(
        config,
        eval_data_path,
        eval_externals_override,
        root=ROOT,
    )


def load_eval_data(config, eval_data_path: Path) -> np.ndarray:
    """Load eval data using the same shape conventions as the eval pipeline."""
    data, _ = load_eval_arrays(config, eval_data_path)
    return data


def sem(values: np.ndarray) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1) / np.sqrt(len(values)))


def median_mad(values: np.ndarray) -> tuple[float, float]:
    """Return median and (unscaled) median absolute deviation of the finite values."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan"), float("nan")
    median = float(np.median(finite))
    return median, float(np.median(np.abs(finite - median)))


def fmt_plus_minus(center: float, spread: float, decimals: int = 4) -> str:
    return f"{center:.{decimals}f} ± {spread:.{decimals}f}"


def extend_eval_data_for_generation(
    eval_data_raw: np.ndarray,
    warmup_steps: int,
    generation_multiplier: int,
) -> tuple[np.ndarray, int]:
    """Pad eval data so generation can run longer than the measured data window."""
    if generation_multiplier < 1:
        raise ValueError(
            f"generation_multiplier must be >= 1, got {generation_multiplier}"
        )

    free_run_steps = eval_data_raw.shape[0] - warmup_steps
    if free_run_steps <= 0:
        raise ValueError(
            f"warmup_steps ({warmup_steps}) must be less than eval data length "
            f"({eval_data_raw.shape[0]})"
        )

    target_total_steps = warmup_steps + generation_multiplier * free_run_steps
    if target_total_steps <= eval_data_raw.shape[0]:
        return eval_data_raw, free_run_steps

    pad_steps = target_total_steps - eval_data_raw.shape[0]
    padding = np.zeros((pad_steps, *eval_data_raw.shape[1:]), dtype=eval_data_raw.dtype)
    return np.concatenate([eval_data_raw, padding], axis=0), free_run_steps


def save_dynamics_plot(
    run_dir: Path,
    eval_data_raw: np.ndarray,
    eval_traj_compare: jnp.ndarray,
    y_pred: jnp.ndarray,
    warmup_steps: int,
    dim_to_plot: int,
    plot_steps: int | None,
    plot_filename: str,
) -> Path:
    """Save generated dynamics plot for one run."""
    import matplotlib.pyplot as plt

    gt = np.asarray(eval_traj_compare)
    pred = np.asarray(y_pred)
    obs_dim = gt.shape[-1]
    if not 0 <= dim_to_plot < obs_dim:
        raise ValueError(f"plot dim {dim_to_plot} outside valid range [0, {obs_dim})")
    if plot_steps is not None and plot_steps <= 0:
        raise ValueError(f"plot_steps must be > 0, got {plot_steps}")

    generated_steps = pred.shape[0]
    t_plot = generated_steps if plot_steps is None else min(plot_steps, generated_steps)
    if t_plot <= 0:
        raise ValueError("No generated points available for plotting.")

    plt.style.use("seaborn-v0_8-whitegrid")
    label_fs = 14
    tick_fs = 12
    legend_fs = 11

    t = np.arange(t_plot)
    gt_plot_steps = min(gt.shape[0], t_plot)
    t_gt = np.arange(gt_plot_steps)
    gt_trace = gt[:gt_plot_steps, dim_to_plot]
    pred_trace = pred[:t_plot, dim_to_plot]
    context_trace = (
        eval_data_raw[:warmup_steps, dim_to_plot] if warmup_steps > 0 else np.array([])
    )
    context_t = np.arange(-context_trace.shape[0], 0) if context_trace.size else np.array([])

    fig, ax = plt.subplots(figsize=(12, 3.8))
    if context_trace.size:
        ax.plot(
            context_t,
            context_trace,
            color="0.6",
            lw=1.2,
            alpha=0.9,
            label="context",
            zorder=1,
        )
    ax.plot(t_gt, gt_trace, lw=1.3, label="data", zorder=2)
    ax.plot(t, pred_trace, lw=1.2, alpha=0.82, label="generated", zorder=3)
    ax.set_xlabel("time step", fontsize=label_fs)
    ax.set_ylabel(rf"$x_{{{dim_to_plot + 1}}}$", fontsize=label_fs)
    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.legend(
        loc="upper right",
        frameon=True,
        ncol=3 if context_trace.size else 2,
        fontsize=legend_fs,
        handlelength=2.4,
    )
    ax.margins(x=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, alpha=0.28)
    fig.tight_layout()

    out_path = run_dir / plot_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def save_generated_trajectory(
    run_dir: Path,
    y_pred_full: jnp.ndarray,
    trajectory_filename: str,
) -> Path:
    """Save the full generated model trajectory for one run."""
    out_path = run_dir / trajectory_filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, np.asarray(y_pred_full))
    return out_path


def evaluate_run(run_dir: Path, args) -> dict:
    """Load model, generate trajectory, and compute all metrics for one run."""
    config = OmegaConf.load(run_dir / "config.yaml")

    if args.warmup_steps is not None:
        config = patch_config_warmup(config, args.warmup_steps)

    eval_data_path = resolve_eval_data_path(config, args.eval_data)
    eval_externals_path = resolve_eval_externals_path(
        config,
        eval_data_path,
        getattr(args, "eval_externals", None),
    )
    if args.checkpoint_step is not None:
        checkpoint_path = find_checkpoint_path(run_dir, args.checkpoint_step)
    elif args.checkpoint == "best":
        checkpoint_path = find_best_checkpoint_path(run_dir)
    else:
        checkpoint_path = None

    eff_warmup = resolve_warmup_steps(config, for_eval=True)
    forecast_horizon, n_windows = resolve_forecast_settings(config, args, run_dir)

    n_steps = 2 + len(args.metric_names) + 1  # load + predict + each metric + forecast

    print(
        f"    [1/{n_steps}] Loading model (checkpoint: {'latest' if checkpoint_path is None else checkpoint_path.name}) ...",
        flush=True,
    )
    print(f"    Eval data: {eval_data_path}", flush=True)
    print(
        f"    Eval externals: {eval_externals_path or 'none'}",
        flush=True,
    )
    eval_data_raw = load_eval_data(config, eval_data_path)
    eval_generation_data, metric_steps = extend_eval_data_for_generation(
        eval_data_raw,
        eff_warmup,
        args.generation_multiplier,
    )
    eval_externals_generation = None
    eval_externals_raw = None
    if eval_externals_path is not None:
        _, eval_externals_generation = load_eval_arrays(
            config,
            eval_data_path,
            eval_externals_path,
            required_externals_length=eval_generation_data.shape[0],
        )
        eval_externals_raw = eval_externals_generation[: eval_data_raw.shape[0]]
    obs_dim = eval_data_raw.shape[-1]
    model = load_model_from_run(
        run_dir, obs_dim, config=config, checkpoint_path=checkpoint_path
    )

    print(
        f"    [2/{n_steps}] Generating trajectory "
        f"(warmup={eff_warmup}, free-run={args.generation_multiplier}×{metric_steps}) ...",
        flush=True,
    )
    eval_data_jax = jnp.asarray(eval_data_raw)
    eval_generation_jax = jnp.asarray(eval_generation_data)
    eval_externals_generation_jax = (
        jnp.asarray(eval_externals_generation)
        if eval_externals_generation is not None
        else None
    )
    _, y_pred_full = get_predictions(
        model,
        eval_generation_jax,
        config,
        eval_externals=eval_externals_generation_jax,
    )
    trajectory_path = save_generated_trajectory(
        run_dir=run_dir,
        y_pred_full=y_pred_full,
        trajectory_filename=args.trajectory_filename,
    )
    print(f"    Saved generated trajectory → {trajectory_path}", flush=True)
    eval_traj_compare = eval_data_jax[eff_warmup:]
    if args.save_dynamics_plot:
        try:
            plot_path = save_dynamics_plot(
                run_dir=run_dir,
                eval_data_raw=eval_data_raw,
                eval_traj_compare=eval_traj_compare,
                y_pred=y_pred_full,
                warmup_steps=eff_warmup,
                dim_to_plot=args.plot_dim,
                plot_steps=args.plot_steps,
                plot_filename=args.plot_filename,
            )
            print(f"    Saved dynamics plot → {plot_path}", flush=True)
        except Exception as e:
            print(f"    WARNING: failed to save dynamics plot: {e}", flush=True)

    # Only CLI metric kwargs are used; training.metric_kwargs in the run
    # config is ignored so results are fully determined by the CLI call.
    metric_kwargs_by_name = args.metric_kwargs

    metrics = {}
    for i, name in enumerate(args.metric_names, 1):
        label = METRIC_LABELS.get(name, name)
        # All registered metrics (Dstsp) compare state-space distributions,
        # so they use the full generated rollout.
        print(f"    [{2 + i}/{n_steps}] Computing {label} ...", flush=True)
        print(
            f"      true length={eval_traj_compare.shape[0]}, "
            f"generated length={y_pred_full.shape[0]}",
            flush=True,
        )
        m, _ = evaluate_metrics(
            eval_traj_compare,
            y_pred_full,
            metric_names=[name],
            metric_kwargs_by_name=metric_kwargs_by_name,
        )
        metrics.update(m)
        print(f"      → {label}: {metrics[name]:.4f}", flush=True)

    print(
        f"    [{n_steps}/{n_steps}] Computing Forecast RMSE "
        f"(horizon={forecast_horizon}, windows={n_windows}, warmup={eff_warmup}) ...",
        flush=True,
    )
    forecast = windowed_forecast_metrics(
        model,
        eval_data_raw,
        config,
        forecast_horizon=forecast_horizon,
        n_windows=n_windows,
        warmup_steps=eff_warmup,
        eval_externals=eval_externals_raw,
    )
    metrics["forecast_rmse"] = forecast["rmse_mean"]
    print(f"      → Forecast RMSE: {metrics['forecast_rmse']:.4f}", flush=True)
    return metrics


def evaluate_run_task(task: tuple[str, str, Path, argparse.Namespace]) -> dict:
    """Evaluate one run in a worker process and return a structured result."""
    exp_label, setting, run_dir, args = task
    # Spawned workers start fresh, so set the run precision before any JAX work.
    configure_precision(args.use_float64)
    log_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(log_buffer), contextlib.redirect_stderr(
            log_buffer
        ):
            metrics = evaluate_run(run_dir, args)
        return {
            "exp_label": exp_label,
            "setting": setting,
            "run_name": run_dir.name,
            "metrics": metrics,
            "error": None,
            "log": log_buffer.getvalue(),
        }
    except Exception:
        return {
            "exp_label": exp_label,
            "setting": setting,
            "run_name": run_dir.name,
            "metrics": None,
            "error": traceback.format_exc().rstrip(),
            "log": log_buffer.getvalue(),
        }


def print_tagged_log(label: str, log: str) -> None:
    """Print captured worker output with a run label."""
    if not log:
        return
    for line in log.rstrip().splitlines():
        print(f"  {label} | {line}", flush=True)


def evaluate_all_runs(
    groups: dict[tuple, list], args
) -> tuple[dict[tuple, list[dict]], dict[tuple, int]]:
    """Evaluate all discovered runs, optionally using spawned worker processes.

    Returns ``(all_results, failed_counts)``: per (experiment, setting) the
    metrics of successful runs and the number of runs whose evaluation failed.
    """
    all_results: dict[tuple, list[dict]] = {k: [] for k in groups}
    failed_counts: dict[tuple, int] = {k: 0 for k in groups}
    tasks = [
        (exp_label, setting, run_dir, args)
        for (exp_label, setting), run_dirs in groups.items()
        for run_dir in run_dirs
    ]
    total = len(tasks)
    if total == 0:
        return all_results, failed_counts

    if args.num_workers <= 1:
        done = 0
        for exp_label, setting, run_dir, _ in tasks:
            done += 1
            print(
                f"[{done}/{total}] {exp_label} / {setting} / {run_dir.name}",
                flush=True,
            )
            try:
                m = evaluate_run(run_dir, args)
                all_results[(exp_label, setting)].append(
                    _metrics_with_run_id(m, run_dir)
                )
            except Exception:
                failed_counts[(exp_label, setting)] += 1
                print(
                    f"  ERROR: evaluation failed\n{traceback.format_exc().rstrip()}",
                    flush=True,
                )
        return all_results, failed_counts

    max_workers = min(args.num_workers, total)
    print(
        f"Evaluating {total} runs with {max_workers} spawned worker processes.",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    completed_metrics: dict[tuple[str, str, Path], dict] = {}
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=ctx,
    ) as executor:
        future_to_task = {
            executor.submit(evaluate_run_task, task): task for task in tasks
        }
        for done, future in enumerate(
            concurrent.futures.as_completed(future_to_task), 1
        ):
            exp_label, setting, run_dir, _ = future_to_task[future]
            label = f"{exp_label} / {setting} / {run_dir.name}"
            print(f"[{done}/{total}] {label}", flush=True)
            try:
                result = future.result()
            except Exception:
                print(
                    f"  ERROR: worker failed\n{traceback.format_exc().rstrip()}",
                    flush=True,
                )
                continue

            print_tagged_log(label, result["log"])
            if result["error"] is not None:
                print(f"  ERROR: {result['error']}", flush=True)
                continue

            completed_metrics[(exp_label, setting, run_dir)] = result["metrics"]

    for exp_label, setting, run_dir, _ in tasks:
        metrics = completed_metrics.get((exp_label, setting, run_dir))
        if metrics is not None:
            all_results[(exp_label, setting)].append(
                _metrics_with_run_id(metrics, run_dir)
            )
        else:
            failed_counts[(exp_label, setting)] += 1

    return all_results, failed_counts


def _metrics_with_run_id(metrics: dict, run_dir: Path) -> dict:
    """Copy metrics and record the run directory index when it is numeric."""
    recorded = dict(metrics)
    try:
        recorded["run"] = int(run_dir.name)
    except ValueError:
        pass
    return recorded


def format_table(header: list, rows: list) -> str:
    """Format rows as an aligned plain-text table."""
    col_w = [max(len(str(r[i])) for r in [header] + rows) for i in range(len(header))]
    sep = "  ".join("-" * w for w in col_w)

    def fmt_row(r):
        return "  ".join(str(v).ljust(col_w[i]) for i, v in enumerate(r)).rstrip()

    return "\n".join([fmt_row(header), sep] + [fmt_row(row) for row in rows])


def build_result_tables(
    all_results: dict[tuple, list[dict]],
    metric_names: list[str],
    failed_counts: dict[tuple, int] | None = None,
):
    """Build per-run and aggregated result tables.

    Returns (df_raw, df_agg, header, rows): two DataFrames with short column
    names (see METRIC_COLUMNS) for CSV export, plus header/rows of a display
    table showing mean ± SEM and median ± MAD per experiment/setting. Median and
    MAD are computed over finite values only. ``failed_counts`` (runs whose
    evaluation failed) is stored as ``n_failed`` and, if any run failed, shown
    as a last "Failed" column.
    """
    failed_counts = failed_counts or {}
    show_failed = any(failed_counts.values())
    import pandas as pd

    metric_keys = list(metric_names) + ["forecast_rmse"]
    columns = {key: METRIC_COLUMNS.get(key, key) for key in metric_keys}

    raw_records = []
    for (exp_label, setting), run_metrics in all_results.items():
        for i, m in enumerate(run_metrics, 1):
            record = {"experiment": exp_label, "setting": setting, "run": m.get("run", i)}
            record.update({columns[k]: m.get(k, float("nan")) for k in metric_keys})
            raw_records.append(record)
    df_raw = pd.DataFrame(
        raw_records, columns=["experiment", "setting", "run", *columns.values()]
    )

    header = ["Experiment", "Setting", "Runs"] + [
        f"{METRIC_LABELS.get(k, k)} ({stat})"
        for k in metric_keys
        for stat in ("mean ± SEM", "median ± MAD")
    ]
    if show_failed:
        header.append("Failed")
    agg_records, rows = [], []
    for (exp_label, setting), run_metrics in all_results.items():
        n_failed = int(failed_counts.get((exp_label, setting), 0))
        agg_row = {
            "experiment": exp_label,
            "setting": setting,
            "n_runs": len(run_metrics),
            "n_failed": n_failed,
        }
        display_row = [exp_label, setting, len(run_metrics)]
        for key in metric_keys:
            vals = np.array([m[key] for m in run_metrics if key in m], dtype=float)
            n_finite = int(np.isfinite(vals).sum())
            mean_val = float(np.mean(vals)) if len(vals) else float("nan")
            sem_val = sem(vals)
            median_val, mad_val = median_mad(vals)
            # Spread is not meaningful for fewer than two values; leave it blank.
            # Mean/SEM use all runs, median/MAD only finite ones.
            if len(vals) < 2:
                sem_val = float("nan")
            if n_finite < 2:
                mad_val = float("nan")
            agg_row[f"{columns[key]}_mean"] = mean_val
            agg_row[f"{columns[key]}_sem"] = sem_val
            agg_row[f"{columns[key]}_median"] = median_val
            agg_row[f"{columns[key]}_mad"] = mad_val
            for center, spread, n in (
                (mean_val, sem_val, len(vals)),
                (median_val, mad_val, n_finite),
            ):
                if n == 0:
                    display_row.append("N/A")
                elif n == 1:
                    display_row.append(f"{center:.4f}")
                else:
                    display_row.append(fmt_plus_minus(center, spread))
        if show_failed:
            display_row.append(n_failed)
        agg_records.append(agg_row)
        rows.append(display_row)
    df_agg = pd.DataFrame(agg_records)
    return df_raw, df_agg, header, rows


def discover_run_groups(
    results_dirs: list[str],
) -> tuple[dict[tuple, list], dict[str, Path]]:
    """Discover run directories grouped by experiment and setting.

    Accepted layouts:
      - Direct run: <run>/config.yaml
      - Run parent: <parent>/<run>/config.yaml (each run is its own setting)
      - Grid search: <grid>/<setting>/<run>/config.yaml
      - One grid setting: <grid>/<setting>/<run>/config.yaml passed as
        <grid>/<setting>; recognized by numeric run folders (001, 002, ...)

    Experiments are named after their folder; two different folders with the
    same name are told apart by their path relative to the repository root.
    """
    groups: dict[tuple, list] = {}
    results_paths_by_exp: dict[str, Path] = {}
    missing_paths: list[Path] = []

    def add_group(
        exp_label: str,
        setting: str,
        run_dirs: list[Path],
        out_dir: Path,
    ) -> None:
        existing = results_paths_by_exp.get(exp_label)
        if existing is not None and existing.resolve() != out_dir.resolve():
            # Same folder name, different experiment: use the relative path.
            try:
                exp_label = str(out_dir.resolve().relative_to(ROOT.resolve()))
            except ValueError:
                exp_label = str(out_dir.resolve())
        groups.setdefault((exp_label, setting), []).extend(run_dirs)
        results_paths_by_exp[exp_label] = out_dir

    for results_dir in results_dirs:
        results_path = Path(results_dir)
        if not results_path.is_absolute():
            results_path = ROOT / results_path

        if not results_path.exists():
            missing_paths.append(results_path)
            continue
        if not results_path.is_dir():
            raise NotADirectoryError(f"Results path is not a directory: {results_path}")

        if (results_path / "config.yaml").exists():
            add_group(
                exp_label=results_path.name,
                setting=SINGLE_RUN_SETTING,
                run_dirs=[results_path],
                out_dir=results_path,
            )
            continue

        direct_run_dirs = sorted(
            d
            for d in results_path.iterdir()
            if d.is_dir() and (d / "config.yaml").exists()
        )
        if direct_run_dirs and all(d.name.isdigit() for d in direct_run_dirs):
            # A single grid-search setting folder (runs 001, 002, ...).
            add_group(
                exp_label=results_path.parent.name,
                setting=results_path.name,
                run_dirs=direct_run_dirs,
                out_dir=results_path.parent,
            )
            continue
        if direct_run_dirs:
            exp_label = results_path.name
            for run_dir in direct_run_dirs:
                add_group(
                    exp_label=exp_label,
                    setting=run_dir.name,
                    run_dirs=[run_dir],
                    out_dir=results_path,
                )
            continue

        exp_label = results_path.name
        for setting_dir in sorted(d for d in results_path.iterdir() if d.is_dir()):
            run_dirs = sorted(
                d
                for d in setting_dir.iterdir()
                if d.is_dir() and (d / "config.yaml").exists()
            )
            if run_dirs:
                add_group(
                    exp_label=exp_label,
                    setting=setting_dir.name,
                    run_dirs=run_dirs,
                    out_dir=results_path,
                )

    if missing_paths:
        missing = "\n  ".join(str(path) for path in missing_paths)
        raise FileNotFoundError(
            "Results directory not found. Run training first or pass "
            f"--results-dir explicitly:\n  {missing}"
        )
    if not groups:
        searched = "\n  ".join(
            str(
                Path(results_dir)
                if Path(results_dir).is_absolute()
                else ROOT / results_dir
            )
            for results_dir in results_dirs
        )
        raise FileNotFoundError(
            "No run directories with config.yaml were found under:\n"
            f"  {searched}\n"
            "Accepted layouts:\n"
            "  results/runs/<run>/config.yaml\n"
            "  results/runs/<run_parent>/<run>/config.yaml\n"
            "  results/grid_search/<experiment>/<setting>/<run>/config.yaml"
        )

    return groups, results_paths_by_exp


def filter_settings(
    groups: dict[tuple, list],
    results_paths_by_exp: dict[str, Path],
    patterns: list[str] | None,
) -> tuple[dict[tuple, list], dict[str, Path]]:
    """Keep only the groups whose setting matches one of the glob patterns."""
    if patterns is None:
        return groups, results_paths_by_exp

    kept = {
        key: run_dirs
        for key, run_dirs in groups.items()
        if any(fnmatch.fnmatchcase(key[1], pattern) for pattern in patterns)
    }
    if not kept:
        available = ", ".join(sorted({setting for _, setting in groups}))
        raise ValueError(
            f"No settings match --settings {patterns}. Available: {available}."
        )
    kept_experiments = {exp_label for exp_label, _ in kept}
    kept_paths = {
        exp_label: path
        for exp_label, path in results_paths_by_exp.items()
        if exp_label in kept_experiments
    }
    return kept, kept_paths


def resolve_float64(groups: dict[tuple, list]) -> bool:
    """Return the ``use_float64`` setting shared by all runs.

    Raises when runs were trained with different settings, since one JAX
    process can only evaluate at one precision.
    """
    by_setting: dict[bool, list[str]] = {}
    for run_dirs in groups.values():
        for run_dir in run_dirs:
            with open(run_dir / "config.yaml") as f:
                cfg = yaml.safe_load(f) or {}
            key = bool(cfg.get("use_float64", False))
            by_setting.setdefault(key, []).append(str(run_dir))
    if len(by_setting) > 1:
        lines = "\n".join(
            f"  use_float64={f64}: {len(runs)} run(s), e.g. {runs[0]}"
            for f64, runs in by_setting.items()
        )
        raise ValueError(
            "Runs were trained with different use_float64 settings:\n"
            f"{lines}\nEvaluate them in separate calls (e.g. with --settings)."
        )
    return next(iter(by_setting))


def main():
    args = parse_args()
    # --device is optional (None keeps the current CUDA_VISIBLE_DEVICES).
    visible_devices = [part for part in (args.device or "").split(",") if part]
    if args.device != "cpu" and len(visible_devices) > 1 and args.num_workers > 1:
        raise ValueError(
            "Distributed multi-device evaluation requires --num-workers 1; "
            "multiple workers would contend for the same device mesh."
        )

    print("=" * 70)
    print("Run Evaluation")
    print("=" * 70)
    print(f"  Results dirs   : {args.results_dir}")
    print(f"  Settings       : {args.settings or 'all'}")
    print(f"  Metrics        : {args.metric_names}")
    print(
        f"  Warmup steps   : {'from config' if args.warmup_steps is None else args.warmup_steps}"
    )
    print(
        f"  Forecast horizon: "
        f"{'from config' if args.forecast_horizon is None else args.forecast_horizon}"
    )
    print(
        f"  Forecast windows: {'from config' if args.n_windows is None else args.n_windows}"
    )
    print(f"  Generation mult.: {args.generation_multiplier}")
    print(f"  Num workers     : {args.num_workers}")
    eval_data_msg = (
        f"{args.eval_data} (overrides per-run config)"
        if args.eval_data is not None
        else "from each run config (data.eval_path, then data.path)"
    )
    print(f"  Eval data      : {eval_data_msg}")
    eval_externals_msg = (
        f"{args.eval_externals} (overrides per-run config)"
        if args.eval_externals is not None
        else (
            "from each run config (data.eval_externals_path, then "
            "data.externals_path when using data.path)"
        )
    )
    print(f"  Eval externals : {eval_externals_msg}")
    print(
        f"  Checkpoint     : "
        f"{f'step {args.checkpoint_step}' if args.checkpoint_step is not None else args.checkpoint}"
    )
    print(f"  Save plot      : {args.save_dynamics_plot}")
    if args.save_dynamics_plot:
        print(f"  Plot dim       : {args.plot_dim}")
        print(f"  Plot steps     : {'all' if args.plot_steps is None else args.plot_steps}")
        print(f"  Plot filename  : {args.plot_filename}")
    print(f"  Trajectory file: {args.trajectory_filename}")
    print(f"  Metric kwargs  : {args.metric_kwargs or 'none (metric defaults)'}")
    print("=" * 70 + "\n")

    groups, results_paths_by_exp = filter_settings(
        *discover_run_groups(args.results_dir), args.settings
    )
    args.use_float64 = resolve_float64(groups)
    configure_precision(args.use_float64)
    print(
        f"Precision: {'float64' if args.use_float64 else 'float32'}, "
        "matmul highest\n"
    )

    all_results, failed_counts = evaluate_all_runs(groups, args)

    from datetime import datetime

    df_raw, df_agg, header, rows = build_result_tables(
        all_results, args.metric_names, failed_counts
    )
    print("\n" + format_table(header, rows))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if df_raw.empty:
        print(
            "\nNo per-run results to save (all evaluations failed or produced no rows)."
        )
    else:
        for exp_label, out_dir in results_paths_by_exp.items():
            raw_path = out_dir / f"raw_{timestamp}.csv"
            agg_path = out_dir / f"aggregated_{timestamp}.csv"
            summary_path = out_dir / f"summary_{timestamp}.txt"
            df_raw[df_raw["experiment"] == exp_label].to_csv(
                raw_path, index=False, float_format=CSV_FLOAT_FORMAT
            )
            df_agg[df_agg["experiment"] == exp_label].to_csv(
                agg_path, index=False, float_format=CSV_FLOAT_FORMAT
            )
            exp_rows = [r for r in rows if r[0] == exp_label]
            summary_path.write_text(format_table(header, exp_rows) + "\n")
            print(f"\nSaved raw results      → {raw_path}")
            print(f"Saved aggregated table → {agg_path}")
            print(f"Saved summary table    → {summary_path}")


if __name__ == "__main__":
    main()
