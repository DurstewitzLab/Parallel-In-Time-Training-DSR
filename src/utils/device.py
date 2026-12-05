"""Device selection utilities with MIG support.

Supports plain GPU indices (e.g. ``0``), MIG instance specifiers
(e.g. ``"5:1"`` for MIG instance 1 of GPU 5), ``"cpu"``, and ``None``.
Devices are exported to CUDA_VISIBLE_DEVICES as UUIDs (GPU or MIG), which
also works when some GPUs have MIG enabled.
"""

import os
import re
import subprocess
from typing import Dict, Optional, Sequence, Union

DeviceId = Union[int, str, None]


def _query_gpu_map() -> Dict[int, dict]:
    """Parse ``nvidia-smi -L`` and return a mapping of GPU index to info.

    Returns a dict like::

        {
            0: {"uuid": "GPU-xxx", "mig": []},
            5: {"uuid": "GPU-yyy", "mig": ["MIG-aaa", "MIG-bbb"]},
        }
    """
    result = subprocess.run(
        ["nvidia-smi", "-L"], capture_output=True, text=True, check=True
    )
    gpu_map: Dict[int, dict] = {}
    current_gpu: Optional[int] = None

    for line in result.stdout.splitlines():
        gpu_match = re.match(r"GPU (\d+):.*\(UUID:\s+(GPU-[^)]+)\)", line)
        if gpu_match:
            current_gpu = int(gpu_match.group(1))
            gpu_map[current_gpu] = {"uuid": gpu_match.group(2), "mig": []}
            continue
        mig_match = re.search(r"UUID:\s+(MIG-[^)]+)", line)
        if mig_match and current_gpu is not None:
            gpu_map[current_gpu]["mig"].append(mig_match.group(1))

    return gpu_map


def _resolve_device_id(device_id: DeviceId) -> Optional[str]:
    """Resolve a device specifier to a CUDA_VISIBLE_DEVICES value.

    Args:
        device_id: One of:
            - ``None`` -> returns None (use default)
            - ``"cpu"`` -> returns ``""``
            - ``int`` or digit string (e.g. ``0``, ``"3"``) -> GPU UUID
            - ``"X:Y"`` -> MIG instance Y of GPU X (UUID)

    Returns:
        String to set as CUDA_VISIBLE_DEVICES, or None to skip setting it.
    """
    if device_id is None:
        return None
    if device_id == "cpu":
        return ""

    device_str = str(device_id)

    # MIG specifier: "X:Y"
    mig_match = re.fullmatch(r"(\d+):(\d+)", device_str)
    if mig_match:
        gpu_idx = int(mig_match.group(1))
        mig_idx = int(mig_match.group(2))
        gpu_map = _query_gpu_map()
        if gpu_idx not in gpu_map:
            raise ValueError(f"GPU {gpu_idx} not found. Available: {sorted(gpu_map)}")
        mig_list = gpu_map[gpu_idx]["mig"]
        if not mig_list:
            raise ValueError(f"GPU {gpu_idx} has no MIG instances")
        if mig_idx >= len(mig_list):
            raise ValueError(
                f"GPU {gpu_idx} has {len(mig_list)} MIG instance(s), "
                f"requested index {mig_idx}"
            )
        return mig_list[mig_idx]

    # Plain GPU index
    if device_str.isdigit():
        gpu_idx = int(device_str)
        gpu_map = _query_gpu_map()
        if gpu_idx not in gpu_map:
            raise ValueError(f"GPU {gpu_idx} not found. Available: {sorted(gpu_map)}")
        info = gpu_map[gpu_idx]
        if info["mig"]:
            raise ValueError(
                f"GPU {gpu_idx} has MIG enabled; select an instance with "
                f"'{gpu_idx}:<instance>' (0..{len(info['mig']) - 1})."
            )
        return info["uuid"]

    raise ValueError(
        f"Invalid device specifier: {device_id!r}. "
        "Use int, 'X:Y' for MIG, 'cpu', or None."
    )


def set_cuda_device(device_id: DeviceId) -> None:
    """Set CUDA_VISIBLE_DEVICES environment variable.

    This must be called BEFORE importing JAX.

    Args:
        device_id: CUDA device ID — int for a GPU index, ``"X:Y"`` for a
            MIG instance, ``"cpu"`` to disable GPUs, or ``None`` for default.
    """
    resolved = _resolve_device_id(device_id)
    if resolved is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = resolved


def set_cuda_devices(device_ids: Sequence[DeviceId]) -> None:
    """Expose several CUDA devices to one JAX process.

    This must be called before JAX initializes its backend. ``None`` and
    ``"cpu"`` are intentionally rejected because an explicit multi-device
    selection must contain only concrete GPU or MIG identifiers.
    """
    if not device_ids:
        raise ValueError("At least one CUDA device must be specified.")
    if any(device_id is None or device_id == "cpu" for device_id in device_ids):
        raise ValueError(
            "A CUDA device list may contain only GPU indices or MIG identifiers."
        )

    resolved = [_resolve_device_id(device_id) for device_id in device_ids]
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"CUDA device list contains duplicates: {list(device_ids)!r}")
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(resolved)
