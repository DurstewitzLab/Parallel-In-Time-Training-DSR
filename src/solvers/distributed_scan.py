"""Associative scan over a time axis sharded across local JAX devices."""

from functools import lru_cache
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, PartitionSpec as P


PyTree = Any


@lru_cache(maxsize=None)
def _sequence_mesh(num_devices: int) -> Mesh:
    devices = jax.devices()
    if num_devices < 1:
        raise ValueError("num_devices must be positive.")
    if num_devices > len(devices):
        raise ValueError(
            f"Requested {num_devices} scan devices, but JAX has {len(devices)}."
        )
    return Mesh(np.asarray(devices[:num_devices]), axis_names=("seq",))


def distributed_affine_scan(
    combine: Callable[[PyTree, PyTree], PyTree],
    apply: Callable[[PyTree, jax.Array], jax.Array],
    elems: PyTree,
    identity: PyTree,
    initial: jax.Array,
    *,
    num_devices: int,
) -> jax.Array:
    """Evaluate affine scan states without globally fixing transform matrices.

    Each device scans its local transforms, while the cross-device prefix is
    applied once to ``initial`` to obtain that chunk's initial state. Local
    prefixes then act on a vector rather than being composed with another
    matrix at every timestep.
    """
    leaves, treedef = jax.tree_util.tree_flatten(elems)
    identity_leaves, identity_treedef = jax.tree_util.tree_flatten(identity)
    if treedef != identity_treedef:
        raise ValueError("elems and identity must have the same pytree structure.")
    if not leaves:
        raise ValueError("elems must contain at least one array leaf.")

    length = leaves[0].shape[0]
    if length < 1:
        raise ValueError("Cannot scan an empty sequence.")
    if any(leaf.shape[0] != length for leaf in leaves):
        raise ValueError("All elems leaves must have the same leading dimension.")

    pad = (-length) % num_devices
    if pad:
        padded_leaves = [
            jnp.concatenate(
                [
                    leaf,
                    jnp.broadcast_to(
                        identity_leaf, (pad,) + identity_leaf.shape
                    ).astype(leaf.dtype),
                ],
                axis=0,
            )
            for leaf, identity_leaf in zip(leaves, identity_leaves)
        ]
    else:
        padded_leaves = leaves

    mesh = _sequence_mesh(num_devices)
    sequence_specs = tuple(P("seq") for _ in padded_leaves)

    def per_device(*local_args):
        local_leaves = local_args[:-1]
        replicated_initial = local_args[-1]
        local_elems = jax.tree_util.tree_unflatten(treedef, local_leaves)
        return affine_scan_in_mesh(
            combine,
            apply,
            local_elems,
            identity,
            replicated_initial,
        )

    mapped = jax.shard_map(
        per_device,
        mesh=mesh,
        in_specs=(*sequence_specs, P()),
        out_specs=P("seq"),
    )
    result = mapped(*padded_leaves, initial)
    return result[:length]


def affine_scan_in_mesh(
    combine: Callable[[PyTree, PyTree], PyTree],
    apply: Callable[[PyTree, jax.Array], jax.Array],
    local_elems: PyTree,
    identity: PyTree,
    initial: jax.Array,
) -> jax.Array:
    """Evaluate local affine prefixes inside an existing ``seq`` mesh."""
    local_prefixes = jax.lax.associative_scan(combine, local_elems, axis=0)
    local_totals = jax.tree.map(lambda leaf: leaf[-1], local_prefixes)
    gathered_totals = jax.tree.map(
        lambda leaf: jax.lax.all_gather(leaf, "seq", axis=0),
        local_totals,
    )
    inclusive_chunk_prefixes = jax.lax.associative_scan(
        combine, gathered_totals, axis=0
    )
    exclusive_chunk_prefixes = jax.tree.map(
        lambda identity_leaf, prefix_leaf: jnp.concatenate(
            [identity_leaf[None], prefix_leaf[:-1]], axis=0
        ),
        identity,
        inclusive_chunk_prefixes,
    )
    chunk_index = jax.lax.axis_index("seq")
    carry = jax.tree.map(lambda leaf: leaf[chunk_index], exclusive_chunk_prefixes)
    chunk_initial = apply(carry, initial)
    return jax.vmap(lambda elem: apply(elem, chunk_initial))(local_prefixes)
