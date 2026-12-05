"""Checkpoint storage utilities."""

import json
from pathlib import Path
from typing import Any, Dict, Optional

import equinox as eqx


def save_checkpoint(
    model: eqx.Module,
    optimizer_state: Any,
    step: int,
    checkpoint_dir: Path,
    keep_last_n: int = 5,
):
    """Save a model checkpoint.

    Args:
        model: Model to save
        optimizer_state: Optimizer state
        step: Current training step
        checkpoint_dir: Directory to save checkpoints
        keep_last_n: Number of recent checkpoints to keep
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = checkpoint_dir / f"checkpoint_{step}.eqx"
    eqx.tree_serialise_leaves(str(checkpoint_path), model)

    opt_path = checkpoint_dir / f"optimizer_{step}.eqx"
    eqx.tree_serialise_leaves(str(opt_path), optimizer_state)

    if keep_last_n > 0:
        checkpoints = sorted(
            checkpoint_dir.glob("checkpoint_*.eqx"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        optimizers = sorted(
            checkpoint_dir.glob("optimizer_*.eqx"),
            key=lambda p: int(p.stem.split("_")[1]),
        )

        for old_checkpoint in checkpoints[:-keep_last_n]:
            old_checkpoint.unlink()
        for old_optimizer in optimizers[:-keep_last_n]:
            old_optimizer.unlink()


def save_best_checkpoint(
    model: eqx.Module,
    optimizer_state: Any,
    step: int,
    metric_values: Dict[str, float],
    checkpoint_dir: Path,
) -> None:
    """Save the best model checkpoint, overwriting any previous best.

    Args:
        model: Model to save
        optimizer_state: Optimizer state
        step: Current training step
        metric_values: Dict of metric name -> value that triggered this save
        checkpoint_dir: Directory to save checkpoints
    """
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    eqx.tree_serialise_leaves(str(checkpoint_dir / "best_model.eqx"), model)
    eqx.tree_serialise_leaves(str(checkpoint_dir / "best_optimizer.eqx"), optimizer_state)

    info = {"step": step, "metric_values": metric_values}
    (checkpoint_dir / "best_model_info.json").write_text(json.dumps(info, indent=2))


def load_checkpoint(
    checkpoint_path: Path,
    model: eqx.Module,
    optimizer_state: Optional[Any] = None,
):
    """Load a model checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load into
        optimizer_state: Optional optimizer state to load

    Returns:
        Loaded model and optionally optimizer state
    """
    checkpoint_path = Path(checkpoint_path)
    model = eqx.tree_deserialise_leaves(str(checkpoint_path), model)

    if optimizer_state is not None:
        opt_path = checkpoint_path.parent / checkpoint_path.name.replace(
            "checkpoint_", "optimizer_"
        )
        if opt_path.exists():
            optimizer_state = eqx.tree_deserialise_leaves(
                str(opt_path), optimizer_state
            )
        return model, optimizer_state

    return model


def get_latest_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    """Get the latest checkpoint path.

    Args:
        checkpoint_dir: Directory containing checkpoints

    Returns:
        Path to latest checkpoint or None if no checkpoints exist
    """
    checkpoint_dir = Path(checkpoint_dir)
    if not checkpoint_dir.exists():
        return None

    checkpoints = list(checkpoint_dir.glob("checkpoint_*.eqx"))
    if not checkpoints:
        return None

    return max(checkpoints, key=lambda p: int(p.stem.split("_")[1]))
