"""Shared training and evaluation helpers."""

from collections import Counter, OrderedDict
from typing import List, Optional, Tuple, Union

import equinox as eqx
import jax
import jax.lax as lax
import jax.nn as jnn
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import DictConfig, OmegaConf

from .regularization import StateRegularizer

_STATE_REG_TYPES = frozenset({"LatentEnergy"})
_RECON_LOSS_KINDS = frozenset({"mse", "mae"})

# Fallbacks for configs that leave a key out; keep in sync with configs/config.yaml.
DEFAULT_GTF_ALPHA = 0.15
DEFAULT_GTF_WARMUP_STEPS = 512
DEFAULT_SSM_WARMUP_STEPS = 500
DEFAULT_EVAL_EVERY = 2500
DEFAULT_METRICS = ("state_space_divergence_gmm",)
DEFAULT_FORECAST_METRICS = {"forecast_horizon": 200, "n_windows": 10}


def normalize_recon_loss(kind) -> str:
    """Validate and normalize a reconstruction-loss name (``mse`` or ``mae``)."""
    if kind is None:
        return "mse"
    name = str(kind).lower().strip()
    if name not in _RECON_LOSS_KINDS:
        raise ValueError(
            f"training.recon_loss must be one of {sorted(_RECON_LOSS_KINDS)}, got {kind!r}."
        )
    return name


def reconstruction_error(pred: jnp.ndarray, target: jnp.ndarray, kind: str = "mse"):
    """Mean reconstruction error: ``mse`` (squared) or ``mae`` (absolute)."""
    kind = normalize_recon_loss(kind)
    if kind == "mae":
        return jnp.mean(jnp.abs(pred - target))
    return jnp.mean((pred - target) ** 2)


def grad_global_norm(grads) -> jnp.ndarray:
    """Global L2 norm of a gradient PyTree (pre-clip diagnostic)."""
    return optax.global_norm(grads)


def _names_for_reg_types(types: List[str]) -> List[str]:
    """Build unique names; duplicate types get ``{type}_{idx}``, singletons use ``{type}``."""
    totals = Counter(types)
    seen: Counter[str, int] = Counter()
    names: List[str] = []
    for reg_type in types:
        if totals[reg_type] > 1:
            names.append(f"{reg_type}_{seen[reg_type]}")
        else:
            names.append(reg_type)
        seen[reg_type] += 1
    return names


def regularizer_names(config: Union[DictConfig, dict]) -> Tuple[List[str], List[str]]:
    """Return ``(param_reg_names, state_reg_names)`` from ``config.training.regularization``."""
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    reg_configs = config.training.get("regularization", [])
    if not reg_configs:
        return [], []

    reg_list = list(reg_configs) if not isinstance(reg_configs, list) else reg_configs
    param_types: List[str] = []
    state_types: List[str] = []
    for reg_cfg in reg_list:
        reg_type = reg_cfg.get("type")
        if reg_type in _STATE_REG_TYPES:
            state_types.append(reg_type)
        else:
            param_types.append(reg_type)
    return _names_for_reg_types(param_types), _names_for_reg_types(state_types)


def stack_reg_losses(regs, target) -> jnp.ndarray:
    """Stack per-regularizer scalar losses; empty list yields shape ``(0,)`` float32 array."""
    if not regs:
        return jnp.zeros((0,), dtype=jnp.float32)
    return jnp.stack([reg(target) for reg in regs])


def split_regularizers(regs):
    """Split regularizers into parameter-level and state-level lists."""
    param_regs = [r for r in regs if not isinstance(r, StateRegularizer)]
    state_regs = [r for r in regs if isinstance(r, StateRegularizer)]
    return param_regs, state_regs


def resolve_warmup_steps(
    config: Union[DictConfig, dict], *, for_eval: bool = False
) -> int:
    """Resolve warmup step count from training config.

    When ``for_eval=True`` for GTF methods, prefers ``eval_warmup_steps`` then
    falls back to ``training.gtf.warmup_steps``. For SSM or training batches,
    uses ``training.warmup_steps`` (SSM) or ``training.gtf.warmup_steps`` (GTF).
    """
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    training = config.training
    method = training.get("method", "ssm_parallel")

    if method == "ssm_parallel":
        return int(training.get("warmup_steps", DEFAULT_SSM_WARMUP_STEPS))
    gtf_warmup = int(
        training.get("gtf", {}).get("warmup_steps", DEFAULT_GTF_WARMUP_STEPS)
    )
    if for_eval:
        W = int(training.get("eval_warmup_steps", 0) or 0)
        return W if W > 0 else gtf_warmup
    return gtf_warmup


def split_seq_targets(
    seq: jnp.ndarray, s_seq: Optional[jnp.ndarray] = None
) -> Tuple[jnp.ndarray, jnp.ndarray, Optional[jnp.ndarray]]:
    """Split observation windows into inputs, targets, and optional externals."""
    x = seq[..., :-1, :]
    y = seq[..., 1:, :]
    s = s_seq[..., :-1, :] if s_seq is not None else None
    return x, y, s


def unpack_gtf_model(model):
    """Return ``(rnn, obs_model)`` from a GTF/DEER model tuple."""
    if not isinstance(model, tuple) or len(model) != 2:
        raise TypeError(
            "GTF/DEER model must be an (rnn, obs_model) tuple with "
            "LinearObs."
        )
    return model[0], model[1]


def gtf_trainable_filter(model, *, freeze_obs_B: bool = False):
    """Boolean PyTree: True for trainable leaves. Optionally freeze LinearObs.B."""
    filt = jax.tree_util.tree_map(eqx.is_inexact_array, model)
    if freeze_obs_B:
        filt = eqx.tree_at(lambda m: m[1].B, filt, False)
    return filt


def obs_forcing_kwargs(obs_model, *, stop_gradient: bool = False) -> dict:
    """Build B_pinv/obs_B kwargs from a supported GTF observation model."""
    B_pinv = obs_model.inverse()
    obs_B = obs_model.B
    if stop_gradient:
        B_pinv = lax.stop_gradient(B_pinv)
        obs_B = lax.stop_gradient(obs_B)
    return dict(B_pinv=B_pinv, obs_B=obs_B)


def collect_shplrnn_params(rnn, obs_model=None) -> OrderedDict:
    """Extract shPLRNN parameter arrays for visualization."""
    params = OrderedDict()
    effective = (
        rnn.effective_parameters()
        if hasattr(rnn, "effective_parameters")
        else {}
    )
    if hasattr(rnn, "A"):
        params["A"] = np.asarray(rnn.A)
        if "A" in effective:
            params["A_eff"] = np.asarray(effective["A"])
        else:
            use_tanh = getattr(rnn, "use_tanh_A", False)
            A_eff = jnn.tanh(rnn.A) if use_tanh else rnn.A
            params["A_eff"] = np.asarray(A_eff)
    if hasattr(rnn, "W1"):
        params["W1"] = np.asarray(rnn.W1)
    if hasattr(rnn, "h1"):
        params["h1"] = np.asarray(rnn.h1)
    if hasattr(rnn, "W2"):
        params["W2"] = np.asarray(rnn.W2)
    elif "W2" in effective:
        params["W2_eff"] = np.asarray(effective["W2"])
    if hasattr(rnn, "W2_left"):
        params["W2_left"] = np.asarray(rnn.W2_left)
    if hasattr(rnn, "W2_right"):
        params["W2_right"] = np.asarray(rnn.W2_right)
    if hasattr(rnn, "h2"):
        params["h2"] = np.asarray(rnn.h2)
    if hasattr(rnn, "C"):
        C_arr = np.asarray(rnn.C)
        if C_arr.shape[-1] > 0:
            params["C"] = C_arr
    if obs_model is not None and hasattr(obs_model, "B"):
        B_obs = np.asarray(obs_model.B)
        params["B_obs"] = B_obs
        try:
            B_svs = np.asarray(jnp.linalg.svdvals(obs_model.B))
            if not np.all(np.isfinite(B_svs)):
                import warnings
                warnings.warn(
                    "Non-finite singular values while collecting observation-model "
                    "diagnostics; plotting sv(B) as NaN.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                B_svs = np.full(B_svs.shape, np.nan)
        except (np.linalg.LinAlgError, RuntimeError) as exc:
            import warnings
            warnings.warn(
                "Observation-model diagnostic SVD failed; plotting sv(B) as NaN. "
                f"Error: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            B_svs = np.full(min(B_obs.shape), np.nan)
        params["sv(B)"] = B_svs
    return params
