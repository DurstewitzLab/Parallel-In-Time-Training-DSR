"""Regularizers for shPLRNN / SSM models.

This module exposes a small set of regularizer classes, all driven by a
single generic p-norm penalty (``mean(|x|**p)``). Each regularizer is
applied to a flat RNN model (e.g. ``shPLRNN``) or a composed model
``(recurrent, obs)`` -- a 2-tuple/list or ``eqx.nn.Sequential`` -- and
silently returns ``0.0`` when the relevant parameters are not present.

Top-level pieces
----------------
- :class:`Penalty` -- ``Penalty.penalty(values, p, variance=None)`` is the
  single, generic penalty used everywhere: ``mean(|values|**p)``, or
  ``mean(|values|**p / variance**(p/2))`` when ``variance`` is set (MAR uses
  this only for randomly initialized weight blocks if ``init_scale``).
- :class:`RNNComponents` / :func:`extract_components` -- one extraction
  point that walks the model (flat or composed, with or without
  ``effective_parameters``) and returns every potentially-relevant tensor
  together with a ``family`` tag in ``{"SHPLRNN", "SSM", "UNKNOWN"}``.
- :class:`MARRegularizer` -- one MAR class that auto-dispatches to a
  family-specific ``@staticmethod`` template (``_penalty_shplrnn`` /
  ``_penalty_ssm``). ``init_scale=True`` applies uniform fan-in
  initialization variance only to randomly initialized weight matrices
  (``W1``/``W2`` for shPLRNN); all other MAR terms use the unscaled
  generic p-norm.
- :class:`ParameterRegularizer` -- generic single-tensor penalty on a
  named target (e.g. ``"recurrent.U"``, ``"recurrent.h"``).
- :class:`BRegularizer` -- p-norm penalty on ``obs.B``; optional
  ``reg_units`` restricts to the last ``reg_units`` latent columns.
- :class:`BConditionRegularizer` -- penalizes the condition number of
  ``obs.B`` (kept separate; operates on singular values).
- :class:`StateRegularizer` and its subclass
  :class:`LatentEnergyRegularizer` -- regularizers that act on latent-state
  trajectories.
- :func:`create_regularizers` -- config-driven factory.

YAML config surface
-------------------
Each entry in ``training.regularization`` has a ``type``:

  - ``MAR`` (lambda, reg_units, p=2.0, reg_h2=True,
    init_scale=True, min_variance=1e-12).
  - ``U`` / ``h`` (lambda, p=2.0): single-tensor penalty on
    ``recurrent.U`` / ``recurrent.h`` respectively.
  - ``param`` (target, lambda, p=2.0): single-tensor penalty on an
    arbitrary dotted path (e.g. ``obs.W1``, ``obs.W2``, ``obs.h1``).
  - ``B`` (lambda, p=2.0, reg_units=0): p-norm penalty on ``obs.B``;
    when ``reg_units > 0``, only the last ``reg_units`` latent columns.
  - ``B_cond`` (lambda): condition-number penalty on ``obs.B``.
  - ``LatentEnergy`` (lambda, reg_units): penalty on the size of the
    latent trajectory.
"""

from typing import Callable, List, NamedTuple, Optional, Union

import equinox as eqx
import jax.nn as jnn
import jax.numpy as jnp
from omegaconf import DictConfig


# ---------------------------------------------------------------------------
# Penalty primitive
# ---------------------------------------------------------------------------


class Penalty:
    """Single generic p-norm penalty.

    ``Penalty.penalty(x, p)`` -> ``mean(|x|**p)``.
    ``Penalty.penalty(x, p, variance=v)`` -> ``mean(|x|**p /
    max(v, min_variance)**(p/2))`` (init-scale mode).

    ``p=2.0`` reproduces L2 (``mean(x**2)``); ``p=1.0`` reproduces L1
    (``mean(|x|)``). Non-integer ``p`` is supported and well-defined for
    every term thanks to the ``jnp.abs`` wrapper (which also keeps
    ``mean(|1 - A|**p)`` well-defined when ``A_eff > 1``).
    """

    @staticmethod
    def penalty(
        values: jnp.ndarray,
        p: float,
        variance=None,
        min_variance: float = 1e-12,
    ) -> jnp.ndarray:
        abs_p = jnp.abs(values) ** p
        if variance is None:
            return jnp.mean(abs_p)
        variance = jnp.maximum(variance, min_variance)
        return jnp.mean(abs_p / variance ** (p / 2))


def _recurrence_identity_residual(A_eff: jnp.ndarray) -> jnp.ndarray:
    """Return the displacement from identity for diagonal or full recurrence."""
    if A_eff.ndim == 1:
        return 1.0 - A_eff
    identity = jnp.eye(A_eff.shape[0], dtype=A_eff.dtype)
    return identity - A_eff


# ---------------------------------------------------------------------------
# Component extraction
# ---------------------------------------------------------------------------


class RNNComponents(NamedTuple):
    """Parameters relevant for regularization, with ``None`` for absent fields.

    ``family`` selects the MAR dispatch branch based on recurrent-cell
    dynamics weights:

      - ``"SSM"``     -- ``U`` is present on the recurrent cell.
      - ``"SHPLRNN"`` -- recurrent ``W1`` and ``W2`` are present, without ``U``.
      - ``"UNKNOWN"`` -- none of the above; MAR returns 0.
    """

    A_eff: Optional[jnp.ndarray]
    W1: Optional[jnp.ndarray]
    W2: Optional[jnp.ndarray]
    U: Optional[jnp.ndarray]
    B: Optional[jnp.ndarray]
    C: Optional[jnp.ndarray]
    h2: Optional[jnp.ndarray]
    use_tanh_A: bool
    family: str


_UNKNOWN_COMPONENTS = RNNComponents(
    A_eff=None,
    W1=None,
    W2=None,
    U=None,
    B=None,
    C=None,
    h2=None,
    use_tanh_A=False,
    family="UNKNOWN",
)


def _is_composed(model) -> bool:
    """True iff ``model`` is a 2-tuple/list or 2-layer ``eqx.nn.Sequential``."""
    if isinstance(model, (tuple, list)) and len(model) == 2:
        return True
    if isinstance(model, eqx.nn.Sequential) and len(model) == 2:
        return True
    return False


def _nonempty(tensor):
    """Return ``tensor`` if it has ``>0`` trailing columns, else ``None``."""
    if tensor is None:
        return None
    if hasattr(tensor, "shape") and tensor.shape[-1] == 0:
        return None
    return tensor


def extract_components(model) -> RNNComponents:
    """Return :class:`RNNComponents` for ``model`` (flat or composed).

    Uses ``recurrent.effective_parameters()`` when available; otherwise reads
    attributes directly. MAR family dispatch is based on recurrent dynamics:
    recurrent ``U`` selects the SSM branch even when the observation model has
    ``W1``/``W2`` parameters. ``B`` is taken from the observation model when
    present. ``h2`` falls back to ``h`` so that ``DiagonalLinearRecurrence``
    contributes its bias under the same name.

    Empty externals matrices (``C`` with zero columns) are normalized to
    ``None`` so MAR's ``C`` term is silently dropped when no externals are
    configured.
    """
    if _is_composed(model):
        recurrent, obs = model[0], model[1]
    else:
        recurrent, obs = model, None

    if recurrent is None or not hasattr(recurrent, "A"):
        return _UNKNOWN_COMPONENTS

    use_tanh = bool(getattr(recurrent, "use_tanh_A", False))

    if hasattr(recurrent, "effective_parameters"):
        params = recurrent.effective_parameters()
        A_eff = params["A"]
        W1 = params.get("W1")
        W2 = params.get("W2")
        C = _nonempty(params.get("C"))
        h2 = params.get("h2", params.get("h"))
    else:
        A_eff = jnn.tanh(recurrent.A) if use_tanh else recurrent.A
        W1 = getattr(recurrent, "W1", None)
        W2 = getattr(recurrent, "W2", None)
        C = _nonempty(getattr(recurrent, "C", None))
        h2 = getattr(recurrent, "h2", getattr(recurrent, "h", None))

    U = getattr(recurrent, "U", None)

    B = None
    if obs is not None:
        B = getattr(obs, "B", None)

    if U is not None:
        family = "SSM"
    elif W1 is not None and W2 is not None:
        family = "SHPLRNN"
    else:
        family = "UNKNOWN"

    return RNNComponents(
        A_eff=A_eff,
        W1=W1,
        W2=W2,
        U=U,
        B=B,
        C=C,
        h2=h2,
        use_tanh_A=use_tanh,
        family=family,
    )


# ---------------------------------------------------------------------------
# Init-scale variance helpers
# ---------------------------------------------------------------------------


def _uniform_init_variance(fan_in: int) -> float:
    """Per-entry variance of ``U[-1/sqrt(fan_in), 1/sqrt(fan_in)]``."""
    return 1.0 / (3.0 * max(int(fan_in), 1))


def _uniform_fan_in_row_variance(matrix: jnp.ndarray) -> jnp.ndarray:
    """Scalar per-entry uniform-init variance with ``fan_in = shape[-1]``, shape ``(rows, 1)``."""
    v = _uniform_init_variance(int(matrix.shape[-1]))
    return jnp.full((matrix.shape[0], 1), v, dtype=matrix.dtype)


def _uniform_fan_in_col_variance(matrix: jnp.ndarray) -> jnp.ndarray:
    """Scalar per-entry uniform-init variance with ``fan_in = shape[-1]``, shape ``(1, cols)``."""
    v = _uniform_init_variance(int(matrix.shape[-1]))
    return jnp.full((1, matrix.shape[1]), v, dtype=matrix.dtype)


# ---------------------------------------------------------------------------
# MAR regularizer
# ---------------------------------------------------------------------------


class MARRegularizer(eqx.Module):
    """Manifold Attractor Regularization for shPLRNN / SSM models.

    Drives the regulated subspace toward an identity recurrence: diagonal
    recurrence vectors toward ones and full recurrence matrices toward the
    identity matrix. Auto-dispatches by the available dynamics parameters in
    the model:

      - shPLRNN family (``W1`` and ``W2`` present): penalizes
        the recurrence's identity residual, ``W2`` rows, ``W1`` columns,
        ``C`` rows, and
        optionally ``h2`` (gated by ``reg_h2``).
      - SSM family (``U`` on the recurrent cell, regardless of obs model):
        penalizes
        the recurrence's identity residual, ``U`` rows, ``C`` rows, and
        optionally ``h2``.

    When ``reg_units > 0`` each term is restricted to the last ``reg_units``
    latent indices. When ``reg_units == 0`` every term uses the full tensor.

    With ``init_scale=True``, only randomly initialized recurrent weights use
    ``Penalty.penalty(..., variance=...)``: ``W1`` and ``W2`` columns/rows in
    the shPLRNN family, normalized by the uniform-init variance
    ``1/(3 * fan_in)`` (:func:`_uniform_init_variance`). ``fan_in`` is taken
    from the penalized slice: ``L`` for the ``W2`` rows, and ``reg_units``
    (not the full latent dimension ``M``) for the ``W1`` columns when
    ``reg_units > 0``. This is the normalization used for the paper results.
    The recurrence identity residual, ``C``, ``h2``, and all SSM MAR terms
    never receive a ``variance`` argument.

    Penalty is the generic ``mean(|x|**p)``; ``p=2.0`` (default) gives L2 and
    ``p=1.0`` gives L1.
    """

    lmbda: float
    reg_units: int
    p: float
    reg_h2: bool
    init_scale: bool
    min_variance: float

    def __init__(
        self,
        lmbda: float,
        reg_units: int = 0,
        p: float = 2.0,
        reg_h2: bool = True,
        init_scale: bool = True,
        min_variance: float = 1e-12,
    ):
        self.lmbda = lmbda
        self.reg_units = reg_units
        self.p = float(p)
        self.reg_h2 = reg_h2
        self.init_scale = init_scale
        self.min_variance = float(min_variance)

    @eqx.filter_jit
    def __call__(self, model) -> jnp.ndarray:
        comp = extract_components(model)
        if comp.A_eff is None:
            return 0.0

        dispatch = {
            "SHPLRNN": self._penalty_shplrnn,
            "SSM": self._penalty_ssm,
        }
        fn = dispatch.get(comp.family)
        if fn is None:
            return 0.0

        total = fn(
            comp,
            reg_units=self.reg_units,
            p=self.p,
            reg_h2=self.reg_h2,
            init_scale=self.init_scale,
            min_variance=self.min_variance,
        )
        return self.lmbda * total

    @staticmethod
    def _penalty_shplrnn(
        comp: RNNComponents,
        *,
        reg_units: int,
        p: float,
        reg_h2: bool,
        init_scale: bool,
        min_variance: float,
    ):
        pen = Penalty.penalty
        A_eff, W1, W2, C, h2 = (
            comp.A_eff,
            comp.W1,
            comp.W2,
            comp.C,
            comp.h2,
        )

        A_residual = _recurrence_identity_residual(A_eff)

        if reg_units > 0:
            A_residual = A_residual[-reg_units:]
            W2 = W2[-reg_units:, :]
            W1 = W1[:, -reg_units:]
            if C is not None:
                C = C[-reg_units:, :]
            if h2 is not None:
                h2 = h2[-reg_units:]

        var_W2 = _uniform_fan_in_row_variance(W2) if init_scale else None
        var_W1 = _uniform_fan_in_col_variance(W1) if init_scale else None

        total = pen(A_residual, p, min_variance=min_variance)
        total = total + pen(W2, p, variance=var_W2, min_variance=min_variance)
        total = total + pen(W1, p, variance=var_W1, min_variance=min_variance)
        if C is not None:
            total = total + pen(C, p, min_variance=min_variance)
        if reg_h2 and h2 is not None:
            total = total + pen(h2, p, min_variance=min_variance)
        return total

    @staticmethod
    def _penalty_ssm(
        comp: RNNComponents,
        *,
        reg_units: int,
        p: float,
        reg_h2: bool,
        init_scale: bool,
        min_variance: float,
    ):
        del init_scale  # SSM MAR ignores init_scale (never passes variance).
        pen = Penalty.penalty
        A_eff, U, C, h2 = comp.A_eff, comp.U, comp.C, comp.h2
        A_residual = _recurrence_identity_residual(A_eff)

        if reg_units > 0:
            A_residual = A_residual[-reg_units:]
            U = U[-reg_units:, :]
            if C is not None:
                C = C[-reg_units:, :]
            if h2 is not None:
                h2 = h2[-reg_units:]

        total = pen(A_residual, p, min_variance=min_variance)
        total = total + pen(U, p, min_variance=min_variance)
        if C is not None:
            total = total + pen(C, p, min_variance=min_variance)
        if reg_h2 and h2 is not None:
            total = total + pen(h2, p, min_variance=min_variance)
        return total


# ---------------------------------------------------------------------------
# Single-tensor regularizers
# ---------------------------------------------------------------------------


def _resolve_target(model, target: str, *, strict: bool = False):
    """Return ``model``'s tensor at ``target`` (e.g. ``"recurrent.U"``), or ``None``.

    Supported prefixes:
      - ``"recurrent.<attr>"`` -- composed models only; reads ``model[0]``.
      - ``"obs.<attr>"``       -- composed models only; reads ``model[1]``.
      - ``"<attr>"``           -- reads ``model`` directly (flat models).

    Empty externals matrices (``shape[-1] == 0``) are reported as ``None``
    so that the surrounding penalty contributes zero. With ``strict=True``, a
    target that does not exist in the model raises a ValueError instead of
    returning ``None``.
    """
    owner = None
    if "." in target:
        owner_name, attr = target.split(".", 1)
        if _is_composed(model) and owner_name in ("recurrent", "obs"):
            owner = model[0] if owner_name == "recurrent" else model[1]
    else:
        owner, attr = model, target
    tensor = getattr(owner, attr, None) if owner is not None else None
    if tensor is None and strict:
        raise ValueError(
            f"Regularization target {target!r} does not exist in this model "
            f"({type(model).__name__}). Use 'recurrent.<name>' or 'obs.<name>' "
            "for composed models, e.g. 'obs.W1'."
        )
    return _nonempty(tensor)


def _select_b_columns(B: jnp.ndarray, reg_units: int) -> jnp.ndarray:
    """Return ``B[:, -reg_units:]`` when ``reg_units > 0``, else full ``B``."""
    if reg_units > 0:
        return B[:, -reg_units:]
    return B


class ParameterRegularizer(eqx.Module):
    """Generic single-tensor p-norm penalty on a named target.

    ``target`` is a dotted attribute path -- e.g. ``"recurrent.U"``,
    ``"obs.B"``, ``"recurrent.h"``. Raises a ValueError if the target does not
    exist in the model; an empty externals matrix contributes ``0.0``.
    """

    lmbda: float
    target: str
    p: float

    def __init__(self, lmbda: float, target: str, p: float = 2.0):
        self.lmbda = lmbda
        self.target = target
        self.p = float(p)

    @eqx.filter_jit
    def __call__(self, model) -> jnp.ndarray:
        tensor = _resolve_target(model, self.target, strict=True)
        if tensor is None:
            return 0.0
        return self.lmbda * Penalty.penalty(tensor, self.p)


class BRegularizer(eqx.Module):
    """p-norm penalty on ``obs.B``.

    When ``reg_units > 0``, only the last ``reg_units`` latent columns of
    ``B`` are penalized (matching MAR's latent-index convention). When
    ``reg_units == 0``, the full matrix is used. Returns ``0.0`` when
    ``obs.B`` is absent.
    """

    lmbda: float
    p: float
    reg_units: int

    def __init__(self, lmbda: float, p: float = 2.0, reg_units: int = 0):
        self.lmbda = lmbda
        self.p = float(p)
        self.reg_units = reg_units

    @eqx.filter_jit
    def __call__(self, model) -> jnp.ndarray:
        B = _resolve_target(model, "obs.B")
        if B is None:
            return 0.0
        B = _select_b_columns(B, self.reg_units)
        return self.lmbda * Penalty.penalty(B, self.p)


class BConditionRegularizer(eqx.Module):
    """Condition-number penalty on ``obs.B``.

    ``loss = lmbda * mean((sigma - 1)**2)`` over the singular values of
    ``obs.B``. Drives the SVD of ``obs.B`` toward orthonormal. Returns
    ``0.0`` for flat models or composed models whose ``obs`` has no ``B``.
    """

    lmbda: float

    def __init__(self, lmbda: float):
        self.lmbda = lmbda

    @eqx.filter_jit
    def __call__(self, model) -> jnp.ndarray:
        if not _is_composed(model):
            return 0.0
        obs = model[1]
        if not hasattr(obs, "B"):
            return 0.0
        svs = jnp.linalg.svdvals(obs.B)
        return self.lmbda * jnp.mean((svs - 1.0) ** 2)


# ---------------------------------------------------------------------------
# State regularizers
# ---------------------------------------------------------------------------


class StateRegularizer(eqx.Module):
    """Base class for regularizers that act on latent-state trajectories.

    Subclasses receive a ``(batch, time, latent_dim)`` array and use
    :meth:`_select` to pick the regulated dimensions -- the last
    ``reg_units`` when ``reg_units > 0``, otherwise the last ``ceil(M / 2)``
    latent dimensions.
    """

    lmbda: float
    reg_units: int

    def __init__(self, lmbda: float, reg_units: int = 0):
        self.lmbda = lmbda
        self.reg_units = reg_units

    def _select(self, states: jnp.ndarray) -> jnp.ndarray:
        if self.reg_units > 0:
            return states[..., -self.reg_units:]
        return states[..., states.shape[-1] // 2:]


class LatentEnergyRegularizer(StateRegularizer):
    """Penalize ``mean(lat ** 2)`` on the selected latent dimensions."""

    @eqx.filter_jit
    def __call__(self, states: jnp.ndarray) -> jnp.ndarray:
        lat = self._select(states)
        return self.lmbda * jnp.mean(lat ** 2)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def _build_mar(config: Union[DictConfig, dict], cfg) -> MARRegularizer:
    del config
    init_scale = bool(cfg.get("init_scale", True))
    return MARRegularizer(
        lmbda=cfg.get("lambda", 0.0),
        reg_units=cfg.get("reg_units", 0),
        p=cfg.get("p", 2.0),
        reg_h2=cfg.get("reg_h2", True),
        init_scale=init_scale,
        min_variance=cfg.get("min_variance", 1e-12),
    )


def _build_parameter_reg(target: str):
    def builder(config, cfg) -> ParameterRegularizer:
        del config
        return ParameterRegularizer(
            lmbda=cfg.get("lambda", 0.0),
            target=target,
            p=cfg.get("p", 2.0),
        )

    return builder


def _build_param(config: Union[DictConfig, dict], cfg) -> ParameterRegularizer:
    """Build a generic ParameterRegularizer from a free-form ``target`` path."""
    del config
    target = cfg.get("target", None)
    if not target:
        raise ValueError(
            "Regularizer type 'param' requires a non-empty 'target' "
            "(e.g. 'obs.W1', 'obs.W2', 'recurrent.U')."
        )
    return ParameterRegularizer(
        lmbda=cfg.get("lambda", 0.0),
        target=str(target),
        p=cfg.get("p", 2.0),
    )


def _build_b(config: Union[DictConfig, dict], cfg) -> BRegularizer:
    del config
    return BRegularizer(
        lmbda=cfg.get("lambda", 0.0),
        p=cfg.get("p", 2.0),
        reg_units=cfg.get("reg_units", 0),
    )


_REGISTRY: dict[str, Callable[[Union[DictConfig, dict], dict], eqx.Module]] = {
    "MAR": _build_mar,
    "U": _build_parameter_reg("recurrent.U"),
    "param": _build_param,
    "B": _build_b,
    "h": _build_parameter_reg("recurrent.h"),
    "B_cond": lambda config, cfg: BConditionRegularizer(lmbda=cfg.get("lambda", 0.0)),
    "LatentEnergy": lambda config, cfg: LatentEnergyRegularizer(
        lmbda=cfg.get("lambda", 0.0), reg_units=cfg.get("reg_units", 0)
    ),
}


def create_regularizers(config: Union[DictConfig, dict]) -> List[eqx.Module]:
    """Build a list of regularizers from ``config.training.regularization``.

    Each entry is a dict with at least a ``type`` field. Supported types:

      - ``"MAR"``: ``lambda``, ``reg_units``, ``p`` (default ``2.0``),
        ``reg_h2`` (``True``), ``init_scale``
        (``True``), ``min_variance``
        (``1e-12``). Auto-dispatches by RNN family.
      - ``"U"``, ``"h"``: ``lambda``, ``p`` (default ``2.0``).
        Generic single-tensor p-norm penalty on the named target.
      - ``"param"``: ``target``, ``lambda``, ``p`` (default ``2.0``).
        Generic single-tensor p-norm on a dotted path
        (e.g. ``obs.W1``, ``obs.W2``, ``obs.h1``).
      - ``"B"``: ``lambda``, ``p`` (default ``2.0``), ``reg_units``
        (default ``0``). p-norm penalty on ``obs.B``; when ``reg_units > 0``,
        only the last ``reg_units`` latent columns.
      - ``"B_cond"``: ``lambda``. Condition-number penalty on ``obs.B``.
      - ``"LatentEnergy"``: ``lambda``, ``reg_units``.

    Returns an empty list when no regularizers are configured.
    """
    reg_configs = config.training.get("regularization", [])
    if not reg_configs:
        return []

    reg_list = list(reg_configs) if not isinstance(reg_configs, list) else reg_configs
    regularizers: List[eqx.Module] = []
    for reg_cfg in reg_list:
        reg_type = reg_cfg.get("type")
        try:
            builder = _REGISTRY[reg_type]
        except KeyError as exc:
            raise ValueError(f"Unknown regularizer type: {reg_type!r}") from exc
        regularizers.append(builder(config, reg_cfg))
    return regularizers
