"""Training entry point with Hydra integration."""

from datetime import datetime
from pathlib import Path

import hydra
from omegaconf import DictConfig, ListConfig

from src.utils.device import set_cuda_device, set_cuda_devices
from src.utils.precision import configure_precision

import jax

from src.data import build_training_dataset, load_training_data
from src.models.factory import create_gtf_model, create_lin_ssm_model
from src.models.parameters import format_parameter_count
from src.training import GTFDEERTrainer, GTFTrainer, SlowNewtonAbort, Trainer
from src.training.gtf_deer_loss import validate_deer_scan_config
from src.training.helpers import resolve_warmup_steps
from src.utils.seeds import (
    config_to_hash,
    generate_experiment_seed,
    get_prng_key,
    get_random_seed_from_os,
)


def generate_run_id(config_hash: int, seed: int) -> str:
    """Generate a unique run ID from the config hash, the seed and the time."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    hash_short = f"{config_hash:032x}"[:8]
    return f"{timestamp}_{hash_short}_seed{seed}"


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main training function."""
    training_method = cfg.training.get("method", "ssm_parallel")
    deer_cfg = cfg.training.get("deer", {})
    validate_deer_scan_config(cfg)
    scan_backend = deer_cfg.get("scan_backend", "local")
    if scan_backend == "distributed" and training_method != "gtf_deer":
        raise ValueError(
            "training.deer.scan_backend='distributed' is only supported with "
            "training.method='gtf_deer'."
        )

    # Set CUDA device if specified (must be before JAX operations)
    device_id = cfg.get("device")
    is_device_list = isinstance(device_id, (list, tuple, ListConfig))
    devices = list(device_id) if is_device_list else None
    if is_device_list:
        if scan_backend != "distributed":
            raise ValueError(
                "A device list requires training.deer.scan_backend='distributed'."
            )
        if len(devices) < 2:
            raise ValueError("Distributed DEER requires at least two devices.")
        set_cuda_devices(devices)
        print(f"Using CUDA devices: {devices}")
    elif scan_backend == "distributed":
        raise ValueError(
            "Distributed DEER requires `device` to be a list of at least two GPUs."
        )
    elif device_id == "cpu":
        set_cuda_device(device_id)
        print("Using CPU (no GPU)")
    elif device_id is not None:
        set_cuda_device(device_id)
        print(f"Using CUDA device: {device_id}")
    else:
        print("Using default CUDA device")

    # Set floating point precision (must be before JAX operations)
    use_float64 = cfg.get("use_float64", False)
    configure_precision(use_float64)
    print(f"Using {'float64' if use_float64 else 'float32'} precision")

    if scan_backend == "distributed":
        available_devices = jax.devices()
        if len(available_devices) != len(devices):
            raise RuntimeError(
                f"Configured {len(devices)} scan devices, but JAX initialized "
                f"{len(available_devices)}: {available_devices}"
            )
        print(f"Distributed DEER devices: {available_devices}")

    base_seed = cfg.seed
    if base_seed is None:
        base_seed = get_random_seed_from_os()
        print(f"Seed not set in config, using OS entropy: {base_seed}")
        cfg.seed = base_seed

    # Hash the config before a run_id is generated: the generated run_id
    # contains a timestamp and must not change the experiment seed.
    config_hash = config_to_hash(cfg)
    experiment_seed = generate_experiment_seed(base_seed, config_hash, run_index=0)

    if cfg.run_id is None:
        cfg.run_id = generate_run_id(config_hash, base_seed)

    run_dir = Path(cfg.output_dir) / cfg.run_id
    if any((run_dir / "checkpoints").glob("*.eqx")):
        raise FileExistsError(
            f"{run_dir} already contains checkpoints from an earlier run. "
            "Choose a different run_id or delete the folder."
        )

    print(f"Run ID: {cfg.run_id}")
    print(f"Base seed: {base_seed}")
    print(f"Experiment seed: {experiment_seed}")
    print(f"Config hash: {config_hash}")

    data, externals = load_training_data(cfg, training_method)
    obs_dim = data.shape[-1]
    print(f"Data shape: {data.shape}")
    print(f"Observation dimension: {obs_dim}")
    if externals is not None:
        print(f"Externals shape: {externals.shape}")

    dataset = build_training_dataset(
        cfg, data, externals, resolve_warmup_steps(cfg, for_eval=False)
    )

    model_key = get_prng_key(experiment_seed)

    if training_method == "ssm_parallel":
        model = create_lin_ssm_model(model_key, cfg.model, obs_dim)
        print(f"Model created: {cfg.model.recurrent.name} + {cfg.model.obs.name}")
        print(f"Latent dimension: {cfg.model.recurrent.latent_dim}")
        print(f"Trainable parameters: {format_parameter_count(model)}")

        trainer = Trainer(
            model=model,
            dataset=dataset,
            config=cfg,
            run_id=cfg.run_id,
            seed=experiment_seed,
        )

    elif training_method in ("gtf", "gtf_deer"):
        model = create_gtf_model(model_key, cfg.model, obs_dim)

        print(f"Model created: {cfg.model.name} + LinearObs")
        print(f"Latent dimension: {cfg.model.latent_dim}")
        print(f"Trainable parameters: {format_parameter_count(model)}")

        TrainerClass = GTFDEERTrainer if training_method == "gtf_deer" else GTFTrainer
        trainer = TrainerClass(
            model=model,
            dataset=dataset,
            config=cfg,
            run_id=cfg.run_id,
            seed=experiment_seed,
        )

    else:
        raise ValueError(
            f"Unknown training method: {training_method}. "
            f"Available: 'ssm_parallel', 'gtf', 'gtf_deer'"
        )

    print(f"Training method: {training_method}")
    try:
        trainer.train()
    except SlowNewtonAbort as exc:
        print(f"Training aborted: {exc}")
        raise SystemExit(1) from exc

    print(f"Training completed. Results saved to: {trainer.output_dir}")


if __name__ == "__main__":
    main()
