"""Utilities for counting trainable model parameters."""

from collections import OrderedDict
from typing import Any

import equinox as eqx
import jax
import numpy as np


def _is_counted_array(leaf: Any) -> bool:
    """Return True for floating-point array leaves trained by Equinox/Optax."""
    return eqx.is_inexact_array(leaf)


def _num_elements(leaf: Any) -> int:
    return int(np.prod(leaf.shape, dtype=np.int64))


def count_parameters(model: Any) -> int:
    """Count trainable inexact array parameters in an Equinox/JAX pytree.

    This counts stored parameters rather than derived effective parameters. For
    example, low-rank factors are counted as their two factor arrays, not as the
    dense matrix they represent.
    """
    params, _ = eqx.partition(model, _is_counted_array)
    return sum(_num_elements(leaf) for leaf in jax.tree_util.tree_leaves(params))


def _format_path_entry(entry: Any) -> str:
    if isinstance(entry, jax.tree_util.GetAttrKey):
        return entry.name
    if isinstance(entry, jax.tree_util.SequenceKey):
        return str(entry.idx)
    if isinstance(entry, jax.tree_util.DictKey):
        return str(entry.key)
    if isinstance(entry, jax.tree_util.FlattenedIndexKey):
        return str(entry.key)
    return str(entry)


def _format_key_path(path: tuple[Any, ...]) -> str:
    if not path:
        return "<root>"
    return ".".join(_format_path_entry(entry) for entry in path)


def parameter_count_by_leaf(model: Any) -> OrderedDict[str, int]:
    """Return trainable parameter counts keyed by pytree leaf path."""
    counts: OrderedDict[str, int] = OrderedDict()
    for path, leaf in jax.tree_util.tree_leaves_with_path(model):
        if _is_counted_array(leaf):
            counts[_format_key_path(path)] = _num_elements(leaf)
    return counts


def format_parameter_count(model: Any) -> str:
    """Return a stable human-readable total parameter count."""
    return f"{count_parameters(model):,}"
