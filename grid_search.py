"""Grid search orchestrator with exhaustive search and parallel execution."""

import itertools
import multiprocessing as mp
import queue
import shutil
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import hydra
from omegaconf import DictConfig, ListConfig, OmegaConf


def parse_grid_param(param_spec: Any) -> tuple[str, List[Any], Optional[List[Any]]]:
    """Parse a grid parameter specification.

    Args:
        param_spec: Either a list of values or a dict/DictConfig with 'label', 'values',
            and optionally 'value_ids' (same length as values, used for run ID).

    Returns:
        Tuple of (label, values_list, value_ids_list or None)
    """
    if isinstance(param_spec, (dict, DictConfig)):
        if isinstance(param_spec, DictConfig):
            param_spec = OmegaConf.to_container(param_spec, resolve=True)
        label = param_spec.get("label", "")
        values = param_spec.get("values", [])
        value_ids = param_spec.get("value_ids")
        if value_ids is not None and len(value_ids) != len(values):
            raise ValueError(
                f"value_ids must have same length as values ({len(values)}), got {len(value_ids)}"
            )
        return label, values, value_ids
    elif isinstance(param_spec, (list, ListConfig)):
        if isinstance(param_spec, ListConfig):
            param_spec = OmegaConf.to_container(param_spec, resolve=True)
        return "", param_spec, None
    else:
        raise ValueError(f"Invalid grid parameter format: {param_spec}")


def format_value(value: Any) -> str:
    """Format a parameter value for use in run ID.

    Args:
        value: Parameter value

    Returns:
        Formatted string representation
    """
    if isinstance(value, int) and not isinstance(value, bool):
        if value >= 1000 and value % 1000 == 0:
            return f"{value // 1000}k"
        return str(value)
    if isinstance(value, float):
        return str(value)
    s = str(value).replace(" ", "_").replace(".", "_")
    return s.replace("/", "_").replace("\\", "_")


def generate_parameter_combinations(
    base_config: DictConfig,
    grid_params: Dict[str, Any],
    coupled_groups: List[List[str]] = None,
) -> tuple[List[DictConfig], Dict[str, tuple[str, List[Any], Optional[List[Any]]]]]:
    """Generate parameter combinations for grid search.

    Supports both exhaustive (Cartesian product) and coupled modes. In coupled mode,
    parameters in the same group are zipped together element-wise.

    Args:
        base_config: Base configuration
        grid_params: Dictionary mapping config paths to parameter specs
                     (either list of values or dict with 'label' and 'values')
        coupled_groups: List of parameter groups to couple. Each group is a list of
                        parameter paths that should be zipped together. Defaults to [].

    Returns:
        Tuple of (list of configurations, param_metadata dict)
        param_metadata maps param_path -> (label, values_list, value_ids_list or None)
    """
    if not grid_params:
        return [base_config], {}

    if coupled_groups is None:
        coupled_groups = []

    param_names = list(grid_params.keys())
    param_metadata = {}
    param_values = {}

    for param_name in param_names:
        label, values, value_ids = parse_grid_param(grid_params[param_name])
        if not label:
            label = param_name.split(".")[-1]
        param_metadata[param_name] = (label, values, value_ids)
        param_values[param_name] = values

    coupled_params = set()
    for group in coupled_groups:
        if not group:
            continue
        for param in group:
            if param not in param_names:
                raise ValueError(
                    f"Parameter '{param}' in coupled_groups not found in params"
                )
            if param in coupled_params or group.count(param) > 1:
                raise ValueError(
                    f"Parameter '{param}' appears in more than one coupled group."
                )
        group_lengths = [len(param_values[param]) for param in group]
        if len(set(group_lengths)) > 1:
            raise ValueError(
                f"Parameters in coupled group {group} must have the same number of values. "
                f"Got lengths: {dict(zip(group, group_lengths))}"
            )
        coupled_params.update(group)

    uncoupled_params = [p for p in param_names if p not in coupled_params]

    combination_sources = []

    for group in coupled_groups:
        if not group:
            continue
        zipped_values = list(zip(*[param_values[param] for param in group]))
        combination_sources.append(zipped_values)

    for param in uncoupled_params:
        combination_sources.append([(val,) for val in param_values[param]])

    combinations = []
    for combo in itertools.product(*combination_sources):
        flat_values = []
        flat_param_names = []

        source_idx = 0
        for group in coupled_groups:
            if not group:
                continue
            for param_name, value in zip(group, combo[source_idx]):
                flat_param_names.append(param_name)
                flat_values.append(value)
            source_idx += 1

        for param in uncoupled_params:
            flat_param_names.append(param)
            flat_values.append(combo[source_idx][0])
            source_idx += 1

        new_config = OmegaConf.create(OmegaConf.to_container(base_config, resolve=True))

        for param_name, value in zip(flat_param_names, flat_values):
            keys = param_name.split(".")
            target = new_config
            for key in keys[:-1]:
                if isinstance(target, (list, ListConfig)) and key.isdigit():
                    key = int(key)
                elif not isinstance(target, (list, ListConfig)) and key not in target:
                    target[key] = {}
                target = target[key]
            target[keys[-1]] = value

        combinations.append(new_config)

    return combinations, param_metadata


def generate_descriptive_run_id(
    param_values: Dict[str, Any],
    param_metadata: Dict[str, tuple[str, List[Any], Optional[List[Any]]]],
) -> str:
    """Generate a descriptive run ID from parameter values (without run index).

    Args:
        param_values: Dictionary mapping param_path -> value
        param_metadata: Dictionary mapping param_path -> (label, values_list, value_ids or None)

    Returns:
        Descriptive run ID string like "ld10_sl10k" (without run number)
    """
    parts = []
    for param_path, value in sorted(param_values.items()):
        if param_path in param_metadata:
            label, values_list, value_ids_list = param_metadata[param_path]
            if OmegaConf.is_config(value):
                value = OmegaConf.to_container(value, resolve=True)
            # True == 1 in Python, so booleans only match booleans.
            idx = next(
                (
                    i
                    for i, v in enumerate(values_list)
                    if v == value and isinstance(v, bool) == isinstance(value, bool)
                ),
                None,
            )
            if value_ids_list is not None and idx is not None:
                formatted_value = (
                    str(value_ids_list[idx]).replace("/", "_").replace("\\", "_")
                )
            else:
                formatted_value = format_value(value)
            parts.append(f"{label}{formatted_value}")

    run_id = "_".join(parts)
    return run_id


def set_nested_config(config: DictConfig, path: str, value: Any):
    """Set a nested config value by dot-separated path."""
    keys = path.split(".")
    target = config
    for key in keys[:-1]:
        if isinstance(target, (list, ListConfig)) and key.isdigit():
            key = int(key)
        elif not isinstance(target, (list, ListConfig)) and key not in target:
            target[key] = {}
        target = target[key]
    target[keys[-1]] = value


def train_worker(args):
    """Worker function for parallel training.

    Args:
        args: Tuple of (config_dict, run_index, base_seed, total_runs, grid_dir, device_id, run_id)

    Returns:
        Tuple of (run_id, status, message). ``status`` is ``"success"``,
        ``"aborted"`` (Newton iterations exceeded the threshold), or ``"failed"``.
    """
    config_dict, run_index, base_seed, total_runs, grid_dir, device_id, run_id = args

    try:
        # Set CUDA device BEFORE importing JAX
        from src.utils.device import set_cuda_device, set_cuda_devices

        if isinstance(device_id, (list, tuple)):
            set_cuda_devices(device_id)
        else:
            set_cuda_device(device_id)

        config = OmegaConf.create(config_dict)

        # Set floating point precision (must be before JAX operations)
        from src.utils.precision import configure_precision

        configure_precision(config.get("use_float64", False))

        from src.utils.seeds import config_to_hash, generate_experiment_seed

        config_hash = config_to_hash(config)
        experiment_seed = generate_experiment_seed(base_seed, config_hash, run_index)
        config.seed = experiment_seed
        config.run_id = run_id

        # Set output directory (trainer will append run_id, so don't include it here)
        config.output_dir = grid_dir

        import jax
        from src.data import build_training_dataset, load_training_data
        from src.models.factory import create_gtf_model, create_lin_ssm_model
        from src.training import GTFDEERTrainer, GTFTrainer, SlowNewtonAbort, Trainer
        from src.training.helpers import resolve_warmup_steps

        training_method = config.training.get("method", "ssm_parallel")
        data, externals = load_training_data(config, training_method)
        obs_dim = data.shape[-1]
        dataset = build_training_dataset(
            config, data, externals, resolve_warmup_steps(config, for_eval=False)
        )

        model_key = jax.random.PRNGKey(experiment_seed)

        if training_method == "ssm_parallel":
            model = create_lin_ssm_model(model_key, config.model, obs_dim)
            trainer = Trainer(
                model=model,
                dataset=dataset,
                config=config,
                run_id=run_id,
                seed=experiment_seed,
            )
        elif training_method in ("gtf", "gtf_deer"):
            model = create_gtf_model(model_key, config.model, obs_dim)
            TrainerClass = (
                GTFDEERTrainer if training_method == "gtf_deer" else GTFTrainer
            )
            trainer = TrainerClass(
                model=model,
                dataset=dataset,
                config=config,
                run_id=run_id,
                seed=experiment_seed,
            )
        else:
            raise ValueError(f"Unknown training method: {training_method}")

        try:
            trainer.train()
        except SlowNewtonAbort as exc:
            return (run_id, "aborted", str(exc))

        return (run_id, "success", None)

    except Exception as e:
        import traceback

        error_msg = f"{type(e).__name__}: {str(e)}\n{traceback.format_exc()}"
        return (run_id, "failed", error_msg)


def _run_one_job(job_idx: int, job_args: tuple, result_queue: mp.Queue) -> None:
    """Run a single job in this process and put (job_idx, result) on the queue.

    Process exits after the job so GPU memory is fully released.
    """
    try:
        result = train_worker(job_args)
        result_queue.put((job_idx, result))
    except Exception as e:
        result_queue.put((job_idx, (f"run_{job_idx}", "failed", str(e))))


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main grid search function."""
    if not cfg.grid_search.enabled:
        print(
            "Grid search is disabled. Set grid_search.enabled=true to run grid search."
        )
        return

    grid_params = cfg.grid_search.params
    if not grid_params:
        print("No grid search parameters specified. Set grid_search.params in config.")
        return

    from src.training.gtf_deer_loss import validate_deer_scan_config

    validate_deer_scan_config(cfg)
    scan_backend = cfg.training.get("deer", {}).get("scan_backend", "local")
    configured_devices = cfg.get("device")
    if scan_backend == "distributed":
        if not OmegaConf.is_list(configured_devices) or len(configured_devices) < 2:
            raise ValueError(
                "Distributed DEER grid search requires `device` to be a list "
                "of at least two GPUs."
            )
        if cfg.training.get("method") != "gtf_deer":
            raise ValueError(
                "training.deer.scan_backend='distributed' is only supported with "
                "training.method='gtf_deer'."
            )
    elif OmegaConf.is_list(configured_devices):
        raise ValueError(
            "A device list requires training.deer.scan_backend='distributed'."
        )
    if "training.deer.scan_backend" in grid_params:
        raise ValueError(
            "Grid-searching training.deer.scan_backend is unsupported because "
            "device allocation must be fixed before workers start."
        )

    coupled_groups = cfg.grid_search.get("coupled_groups", [])
    if coupled_groups is None:
        coupled_groups = []
    if isinstance(coupled_groups, ListConfig):
        coupled_groups = OmegaConf.to_container(coupled_groups, resolve=True)

    if coupled_groups and isinstance(coupled_groups, list):
        if coupled_groups and isinstance(coupled_groups[0], str):
            coupled_groups = [coupled_groups]

    from src.utils.seeds import get_random_seed_from_os

    base_seed = cfg.seed
    if base_seed is None:
        base_seed = get_random_seed_from_os()
        print(f"Seed not set in config, using OS entropy: {base_seed}")
        cfg.seed = base_seed

    num_runs_per_config = cfg.grid_search.num_runs_per_config
    num_workers = cfg.grid_search.num_workers

    print("=" * 80)
    print("GRID SEARCH")
    print("=" * 80)
    print(f"Base seed: {base_seed}")
    print(f"Runs per config: {num_runs_per_config}")
    print("\nGrid search parameters:")
    for param, spec in grid_params.items():
        if isinstance(spec, (dict, DictConfig)):
            label = spec.get("label", "")
            values = spec.get("values", [])
            print(f"  {param} (label: '{label}'): {values}")
        else:
            print(f"  {param}: {spec}")

    if coupled_groups:
        print("\nCoupled groups:")
        for group in coupled_groups:
            print(f"  {group}")

    combinations, param_metadata = generate_parameter_combinations(
        cfg, grid_params, coupled_groups
    )
    print(f"\nTotal parameter combinations: {len(combinations)}")

    # Use a stable output directory so reruns target the same grid-search folder.
    experiment_label = (cfg.get("run_id") or "").strip().replace("/", "_")
    grid_dir = f"results/grid_search/{experiment_label or 'grid_search'}"
    grid_path = Path(grid_dir)
    if grid_path.exists():
        warnings.warn(
            f"Grid search output directory already exists: {grid_path}. "
            "Approving overwrite will delete all existing contents.",
            UserWarning,
            stacklevel=2,
        )
        try:
            response = input(
                f"Delete existing grid search directory '{grid_path}' and restart? "
                "[y/N]: "
            )
        except EOFError:
            response = ""
        if response.strip().lower() not in {"y", "yes"}:
            print("Aborting grid search; existing output directory was left unchanged.")
            raise SystemExit(1)
        shutil.rmtree(grid_path)
        print(f"Deleted existing grid search directory: {grid_path}")
    print(f"Grid search output: {grid_dir}")

    device_assignments = cfg.grid_search.get("device_assignments")
    total_jobs = len(combinations) * num_runs_per_config

    # One slot per concurrently running job. When a job finishes, the next job
    # takes over its slot (device), so two jobs never share a device entry.
    if scan_backend == "distributed":
        slots = [list(configured_devices)]
        print(
            f"Distributed DEER: one job at a time on devices {slots[0]} "
            "(grid_search.num_workers is not used)."
        )
    elif configured_devices == "cpu":
        slots = ["cpu"] * num_workers
        print(f"Using CPU for all jobs ({num_workers} workers)")
    elif device_assignments:
        slots = list(device_assignments)
        print(f"Device assignments (one worker each): {slots}")
    else:
        slots = [configured_devices] * num_workers
        print(f"Using device {configured_devices} for all jobs ({num_workers} workers)")
    if not slots:
        raise ValueError("grid_search.num_workers must be at least 1.")

    jobs = []
    job_idx = 0
    for combo_idx, combo_config in enumerate(combinations):
        param_values = {}
        for param_path in grid_params.keys():
            keys = param_path.split(".")
            value = combo_config
            for key in keys:
                if isinstance(value, (list, ListConfig)) and key.isdigit():
                    key = int(key)
                value = value[key]
            param_values[param_path] = value

        base_run_id = generate_descriptive_run_id(param_values, param_metadata)

        for run_idx in range(num_runs_per_config):
            run_number = f"{run_idx + 1:03d}"
            run_id = f"{base_run_id}/{run_number}"

            config_dict = OmegaConf.to_container(combo_config, resolve=True)
            jobs.append(
                (
                    config_dict,
                    run_idx,
                    base_seed,
                    len(combinations),
                    grid_dir,
                    None,  # device, set when the job starts
                    run_id,
                )
            )
            job_idx += 1
    print(f"Total training jobs: {total_jobs}")
    print("=" * 80)

    # Run jobs: one process per job so each exit frees GPU memory; limit concurrency.
    # Devices are assigned dynamically: when a job on GPU X finishes, the next job
    # inherits GPU X, preventing two concurrent jobs on the same device.
    from collections import deque

    result_queue = mp.Queue()
    results = [None] * total_jobs
    active = {}  # job_idx -> Process
    job_devices = {}  # job_idx -> device_id
    next_job_idx = 0
    from tqdm import tqdm

    available_devices = deque(slots)

    def _start_job(idx, device_id):
        job = list(jobs[idx])
        job[5] = device_id
        p = mp.Process(
            target=_run_one_job,
            args=(idx, tuple(job), result_queue),
        )
        active[idx] = p
        job_devices[idx] = device_id
        p.start()

    with tqdm(total=total_jobs, desc="Grid search progress") as pbar:
        while next_job_idx < total_jobs or active:
            while available_devices and next_job_idx < total_jobs:
                device_id = available_devices.popleft()
                _start_job(next_job_idx, device_id)
                next_job_idx += 1
            if not active:
                continue
            try:
                finished = [result_queue.get(timeout=10)]
            except queue.Empty:
                # A job that crashes hard (e.g. killed for running out of
                # memory) never reports back; record it as failed instead of
                # waiting forever. Normal exits (code 0) always report first.
                finished = [
                    (
                        idx,
                        (
                            jobs[idx][6],
                            "failed",
                            f"Worker process exited with code {p.exitcode}",
                        ),
                    )
                    for idx, p in active.items()
                    if not p.is_alive() and p.exitcode not in (0, None)
                ]
            for job_idx, result in finished:
                if job_idx not in active:
                    continue
                results[job_idx] = result
                active.pop(job_idx).join()
                available_devices.append(job_devices.pop(job_idx))
                pbar.update(1)

    print("\n" + "=" * 80)
    print("GRID SEARCH SUMMARY")
    print("=" * 80)

    successful = sum(1 for _, status, _ in results if status == "success")
    aborted = sum(1 for _, status, _ in results if status == "aborted")
    failed = sum(1 for _, status, _ in results if status == "failed")

    print(f"Successful runs: {successful}/{total_jobs}")
    print(f"Aborted runs: {aborted}/{total_jobs}")
    print(f"Failed runs: {failed}/{total_jobs}")

    if aborted > 0:
        print("\nAborted runs (Newton iterations exceeded threshold):")
        for run_id, status, message in results:
            if status == "aborted":
                print(f"  {run_id}: {message}")

    if failed > 0:
        print("\nFailed runs:")
        for run_id, status, error in results:
            if status == "failed":
                print(f"\n  {run_id}:")
                print(f"    {error}")

    summary_dir = Path(grid_dir)
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary_path = summary_dir / "summary.txt"
    with open(summary_path, "w") as f:
        f.write("Grid Search Summary\n")
        f.write("=" * 80 + "\n")
        f.write(f"Base seed: {base_seed}\n")
        f.write(f"Runs per config: {num_runs_per_config}\n")
        f.write(f"Total jobs: {total_jobs}\n")
        f.write(f"Successful: {successful}\n")
        f.write(f"Aborted: {aborted}\n")
        f.write(f"Failed: {failed}\n")
        f.write("\nResults:\n")
        status_label = {"success": "SUCCESS", "aborted": "ABORTED", "failed": "FAILED"}
        for run_id, status, error in results:
            f.write(f"{run_id}: {status_label.get(status, status)}\n")
            if status != "success":
                f.write(f"  {error}\n")

    print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()
