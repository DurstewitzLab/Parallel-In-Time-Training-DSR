"""Model factory for creating models from config."""

from typing import Optional

import jax
import equinox as eqx

from omegaconf import DictConfig, OmegaConf

from .obs import LinearObs, shPLRNNObs
from .recurrent import (
    DiagonalLinearRecurrence,
    FullLinearRecurrence,
    GainNormalizedDiagonalLinearRecurrence,
)
from .reformulated import shPLRNN, shPLRNNLowRank

_NONLINEAR_RNN_CLASSES = {
    "shPLRNN": shPLRNN,
    "shPLRNNLowRank": shPLRNNLowRank,
}


def _resolve_target_A(value):
    """Normalize target_A from config: OmegaConf list -> plain list; scalar passthrough."""
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def _resolve_slow_init_dims(
    latent_dim: int,
    initialization_kwargs: dict,
) -> tuple[int, int]:
    """Return ``(fiber_dim, base_dim)`` for slow_init initialization."""
    configured_base_dim = initialization_kwargs.get("base_dim")
    if configured_base_dim is None:
        fiber_dim = latent_dim
        base_dim = 0
    else:
        base_dim = int(configured_base_dim)
        fiber_dim = latent_dim - base_dim
    if base_dim < 0:
        raise ValueError(
            f"slow_init: base_dim must be non-negative (got {base_dim})."
        )
    if fiber_dim < 0:
        raise ValueError(
            "slow_init: base_dim must not exceed latent_dim "
            f"(latent_dim={latent_dim}, base_dim={base_dim})."
        )
    return fiber_dim, base_dim


def _get_initialization_config(model_config: DictConfig) -> tuple[str, dict]:
    """Return ``(type, kwargs)`` for nested initialization configs."""
    initialization = model_config.get("initialization", None)
    if initialization is None:
        return "uniform", {}

    if hasattr(initialization, "get"):
        init_type = initialization.get("type")
        if init_type is None:
            raise ValueError("model.initialization must include a 'type' field.")
        return init_type, {
            key: initialization.get(key)
            for key in initialization
            if key != "type"
        }

    raise ValueError(
        "model.initialization must be a mapping with a 'type' field."
    )


def create_lin_recurrent_cell(
    key: jax.random.PRNGKey,
    config: DictConfig,
    obs_dim: int,
) -> eqx.Module:
    """Create a linear recurrent cell from config (e.g. DiagonalLinearRecurrence).

    Args:
        key: PRNG key
        config: Model configuration
        obs_dim: Observation dimension

    Returns:
        Linear recurrent cell model
    """
    name = config.name
    latent_dim = config.latent_dim
    externals_dim = config.get("externals_dim", 0)
    use_tanh_A = config.get("use_tanh_A", False)
    target_A = _resolve_target_A(config.get("target_A", 0.99))

    if name == "DiagonalLinearRecurrence":
        return DiagonalLinearRecurrence(
            key,
            latent_dim,
            obs_dim,
            externals_dim,
            use_tanh_A=use_tanh_A,
            target_A=target_A,
        )
    elif name == "FullLinearRecurrence":
        return FullLinearRecurrence(
            key,
            latent_dim,
            obs_dim,
            externals_dim,
            use_tanh_A=use_tanh_A,
            target_A=target_A,
            perturbation_scale=config.get("perturbation_scale", 0.01),
        )
    elif name == "GainNormalizedDiagonalLinearRecurrence":
        return GainNormalizedDiagonalLinearRecurrence(
            key,
            latent_dim,
            obs_dim,
            externals_dim,
            use_tanh_A=use_tanh_A,
            target_A=target_A,
        )
    else:
        raise ValueError(f"Unknown recurrent cell: {name}")


def create_obs_model(
    key: jax.random.PRNGKey,
    config: DictConfig,
    latent_dim: int,
    obs_dim: int,
) -> eqx.Module:
    """Create an observation model from config.

    Args:
        key: PRNG key
        config: Model configuration
        latent_dim: Latent dimension
        obs_dim: Observation dimension

    Returns:
        Observation model
    """
    name = config.name

    if name == "shPLRNNObs":
        hidden_dim = config.hidden_dim
        return shPLRNNObs(key, latent_dim, obs_dim, hidden_dim)
    elif name == "LinearObs":
        return LinearObs(key, obs_dim, latent_dim)
    else:
        raise ValueError(f"Unknown observation model: {name}")


def get_reformulated_class(obs_name: str):
    """Get the reformulated model class for a given observation model.

    Args:
        obs_name: Name of the observation model (e.g., "shPLRNNObs")

    Returns:
        Reformulated model class (shPLRNN)

    Raises:
        ValueError: If obs_name is not recognized
    """
    if obs_name == "shPLRNNObs":
        return shPLRNN
    else:
        raise ValueError(f"Unknown observation model: {obs_name}")


def create_lin_ssm_model(
    key: jax.random.PRNGKey,
    model_config: DictConfig,
    obs_dim: int,
) -> eqx.Module:
    """Create a linear SSM (recurrent + obs) from config.

    Args:
        key: PRNG key
        model_config: Model configuration
        obs_dim: Observation dimension

    Returns:
        Sequential model containing [linear recurrent, obs] for training
    """
    key1, key2 = jax.random.split(key, 2)

    if model_config.obs.name == "LinearObs":
        raise ValueError(
            "LinearObs is not supported for ssm_parallel models because it "
            "cannot be reformulated for autonomous evaluation. Use shPLRNNObs."
        )

    recurrent = create_lin_recurrent_cell(key1, model_config.recurrent, obs_dim)
    obs = create_obs_model(
        key2, model_config.obs, model_config.recurrent.latent_dim, obs_dim
    )

    return eqx.nn.Sequential([recurrent, obs])


def create_nonlinear_rnn_model(
    key: jax.random.PRNGKey,
    model_config: DictConfig,
    obs_dim: Optional[int] = None,
) -> eqx.Module:
    """Create a standalone nonlinear RNN for GTF/DEER training.

    Args:
        key: PRNG key
        model_config: Model configuration containing 'name', 'latent_dim',
                      optionally 'hidden_dim', 'w2_rank', 'use_tanh_A',
                      and 'initialization' ('uniform', 'slow_init', or nested
                      {'type': ..., ...}). For 'slow_init': optional
                      'base_dim' and 'target_A'. shPLRNNLowRank also
                      requires 'w2_rank'.
        obs_dim: Observation/data dimension, accepted for API compatibility.
                 RNN initialization depends only on latent dimensions.

    Returns:
        Nonlinear RNN instance (e.g. shPLRNN, shPLRNNLowRank).
    """
    name = model_config.name
    latent_dim = model_config.latent_dim
    hidden_dim = model_config.get("hidden_dim", None)
    w2_rank = model_config.get("w2_rank", None)
    use_tanh_A = model_config.get("use_tanh_A", False)
    initialization, initialization_kwargs = _get_initialization_config(model_config)
    externals_dim = int(model_config.get("externals_dim", 0))

    if name not in _NONLINEAR_RNN_CLASSES:
        raise ValueError(
            f"Unknown model for GTF/DEER training: {name}. "
            f"Available: {', '.join(repr(n) for n in _NONLINEAR_RNN_CLASSES)}"
        )
    model_cls = _NONLINEAR_RNN_CLASSES[name]

    if hidden_dim is None:
        raise ValueError(
            "model.hidden_dim is required for shPLRNN/"
            "shPLRNNLowRank initialization."
        )

    if initialization == "uniform":
        if name == "shPLRNNLowRank":
            if w2_rank is None:
                raise ValueError(
                    "model.w2_rank is required for shPLRNNLowRank initialization."
                )
            return model_cls.random_init(
                key,
                latent_dim,
                hidden_dim,
                int(w2_rank),
                externals_dim=externals_dim,
                use_tanh_A=use_tanh_A,
            )
        return model_cls.random_init(
            key,
            latent_dim,
            hidden_dim,
            externals_dim=externals_dim,
            use_tanh_A=use_tanh_A,
        )

    if initialization == "slow_init":
        fiber_dim, base_dim = _resolve_slow_init_dims(
            latent_dim, initialization_kwargs
        )
        target_A = _resolve_target_A(initialization_kwargs.get("target_A", 0.9999))
        if name == "shPLRNNLowRank":
            if w2_rank is None:
                raise ValueError(
                    "model.w2_rank is required for shPLRNNLowRank slow_init."
                )
            return model_cls.slow_init(
                key,
                fiber_dim,
                base_dim,
                hidden_dim,
                int(w2_rank),
                externals_dim=externals_dim,
                target_A=target_A,
                use_tanh_A=use_tanh_A,
            )
        return model_cls.slow_init(
            key,
            fiber_dim,
            base_dim,
            hidden_dim,
            externals_dim=externals_dim,
            target_A=target_A,
            use_tanh_A=use_tanh_A,
        )

    raise ValueError(
        f"Unknown model.initialization: {initialization}. "
        "Expected 'uniform' or 'slow_init'."
    )


def create_gtf_model(
    key: jax.random.PRNGKey,
    model_config: DictConfig,
    obs_dim: int,
):
    """Create a GTF/DEER model as (rnn, LinearObs).

    Returns:
        Tuple of recurrent model and LinearObs observation model.
    """
    key_rnn, key_obs = jax.random.split(key)
    initialization, _ = _get_initialization_config(model_config)
    rnn = create_nonlinear_rnn_model(key_rnn, model_config, obs_dim)

    latent_dim = model_config.latent_dim
    slow_init = initialization == "slow_init"
    obs_model = LinearObs(key_obs, obs_dim, latent_dim, slow_init=slow_init)
    return (rnn, obs_model)
