"""Seed management and PRNG key generation for reproducible experiments."""

import hashlib
import json
from typing import Any

import jax
import numpy as np
from omegaconf import DictConfig, ListConfig, OmegaConf


def config_to_hash(cfg: DictConfig) -> int:
    """Convert a config to a deterministic hash for seed generation."""
    # Convert config to dict and sort keys for deterministic hashing
    cfg_dict = _config_to_dict(cfg)
    cfg_str = json.dumps(cfg_dict, sort_keys=True)
    cfg_hash = int(hashlib.md5(cfg_str.encode()).hexdigest(), 16)
    return cfg_hash


def _config_to_dict(cfg: Any) -> Any:
    """Recursively convert OmegaConf to native Python types."""
    if isinstance(cfg, DictConfig):
        return {k: _config_to_dict(v) for k, v in cfg.items()}
    elif isinstance(cfg, ListConfig):
        return [_config_to_dict(item) for item in cfg]
    elif isinstance(cfg, list):
        return [_config_to_dict(item) for item in cfg]
    elif isinstance(cfg, dict):
        return {k: _config_to_dict(v) for k, v in cfg.items()}
    else:
        # Use OmegaConf.to_container for any remaining OmegaConf types
        try:
            if OmegaConf.is_config(cfg):
                return OmegaConf.to_container(cfg, resolve=True)
        except Exception:
            pass
        return cfg


def generate_experiment_seed(
    base_seed: int, config_hash: int, run_index: int = 0
) -> int:
    """Generate a seed for an experiment from config hash and run index.

    Args:
        base_seed: Base seed from config
        config_hash: Hash of the configuration
        run_index: Index of the run (for multiple runs per config)

    Returns:
        Deterministic seed for this experiment
    """
    # Combine base seed, config hash, and run index
    combined = (base_seed * 1000003) ^ (config_hash % (2**31)) ^ (run_index * 7919)
    return combined % (2**31)


def get_random_seed_from_os() -> int:
    """Generate a random seed using NumPy's random number generator.

    NumPy's RNG is seeded from OS entropy by default when no seed is set.

    Returns:
        A random integer seed from NumPy's RNG (uses OS entropy)
    """
    # Use NumPy's random number generator which uses OS entropy by default
    return int(np.random.randint(0, 2**31))


def get_prng_key(seed: int) -> jax.random.PRNGKey:
    """Get a JAX PRNG key from a seed."""
    return jax.random.PRNGKey(seed)
