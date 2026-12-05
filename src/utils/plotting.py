"""Plotting utilities for trajectory visualization."""

from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

GT_WARMUP_COLOR = "gray"
MODEL_WARMUP_COLOR = "#8B4513"
GT_GEN_COLOR = "#1f77b4"
MODEL_GEN_COLOR = "#ff7f0e"


def _segment_labels(*, gt: bool, latent: bool = False) -> Tuple[str, str, str]:
    """Return (warmup_label, generated_label, full_label) for legend entries."""
    if latent:
        return "Warmup", "Generated", "Latent"
    if gt:
        return "Ground Truth (warmup)", "Ground Truth", "Ground Truth"
    return "Model (warmup)", "Model Output", "Model Output"


def _plot_with_warmup(
    ax,
    y: np.ndarray,
    warmup_steps: int,
    *,
    gt: bool,
    latent: bool = False,
    show_legend: bool = True,
) -> None:
    """Plot a 1D time series with distinct warmup and generated segments.

    When ``warmup_steps > 0``, the two segments share index ``warmup_steps - 1``
    so the line is continuous at the boundary.
    """
    warmup_label, gen_label, full_label = _segment_labels(gt=gt, latent=latent)
    warmup_color = GT_WARMUP_COLOR if gt else MODEL_WARMUP_COLOR
    gen_color = GT_GEN_COLOR if gt else MODEL_GEN_COLOR

    if warmup_steps <= 0 or warmup_steps >= len(y):
        ax.plot(
            y,
            color=gen_color,
            label=full_label if show_legend else None,
            linewidth=1.0,
            alpha=0.85 if not gt else 1.0,
        )
        return

    # Warmup: [0, W); generated: [W-1, T) — share index W-1 for continuity.
    ax.plot(
        np.arange(warmup_steps),
        y[:warmup_steps],
        color=warmup_color,
        label=warmup_label if show_legend else None,
        linewidth=1.0,
    )
    ax.plot(
        np.arange(warmup_steps - 1, len(y)),
        y[warmup_steps - 1 :],
        color=gen_color,
        label=gen_label if show_legend else None,
        linewidth=1.0,
        alpha=0.85 if not gt else 1.0,
    )


def _plot_3d_with_warmup(
    ax,
    points: np.ndarray,
    warmup_steps: int,
    *,
    gt: bool,
    show_legend: bool = True,
) -> None:
    """Plot a 3D polyline with distinct warmup and generated segments."""
    warmup_label, gen_label, full_label = _segment_labels(gt=gt)
    warmup_color = GT_WARMUP_COLOR if gt else MODEL_WARMUP_COLOR
    gen_color = GT_GEN_COLOR if gt else MODEL_GEN_COLOR

    if warmup_steps <= 0 or warmup_steps >= len(points):
        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color=gen_color,
            label=full_label if show_legend else None,
        )
        return

    # Warmup: [0, W); generated: [W-1, T) — share index W-1 for continuity.
    ax.plot(
        points[:warmup_steps, 0],
        points[:warmup_steps, 1],
        points[:warmup_steps, 2],
        color=warmup_color,
        label=warmup_label if show_legend else None,
    )
    ax.plot(
        points[warmup_steps - 1 :, 0],
        points[warmup_steps - 1 :, 1],
        points[warmup_steps - 1 :, 2],
        color=gen_color,
        label=gen_label if show_legend else None,
    )


def plot_trajectories_3d(
    ground_truth: np.ndarray,
    model_output: np.ndarray,
    warmup_steps: int = 0,
) -> Optional[plt.Figure]:
    """Plot 3D PCA-projected trajectories comparing ground truth and model output.

    PCA is fitted on ground_truth; the same transformation is applied to both
    ground_truth and model_output so they live in the same coordinate frame.

    Args:
        ground_truth: Ground truth trajectory of shape (T, D) where D >= 3.
        model_output: Model-generated trajectory of shape (T, D) where D >= 3.
        warmup_steps: Number of initial timesteps to render as warmup segments.

    Returns:
        matplotlib figure object, or None if D < 3.
    """
    D = ground_truth.shape[1]
    if D < 3 or model_output.shape[1] < 3:
        return None

    if D > 3:
        gt_mean = ground_truth.mean(axis=0)
        gt_centered = ground_truth - gt_mean
        _U, _S, Vt = np.linalg.svd(gt_centered, full_matrices=False)
        pca_basis = Vt[:3]  # (3, D)
        gt_3d = gt_centered @ pca_basis.T
        pred_3d = (model_output - gt_mean) @ pca_basis.T
        axis_labels = ("PC1", "PC2", "PC3")
        title = "3D Trajectory Comparison (PCA)"
    else:
        gt_3d = ground_truth
        pred_3d = model_output
        axis_labels = ("X", "Y", "Z")
        title = "3D Trajectory Comparison"

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    _plot_3d_with_warmup(ax, gt_3d, warmup_steps, gt=True)
    _plot_3d_with_warmup(ax, pred_3d, warmup_steps, gt=False)

    ax.set_xlabel(axis_labels[0])
    ax.set_ylabel(axis_labels[1])
    ax.set_zlabel(axis_labels[2])
    ax.set_title(title)
    ax.legend()

    return fig


def plot_time_traces(
    z_latent: np.ndarray, warmup_steps: int = 0
) -> plt.Figure:
    """Plot time traces of latent activity, one subplot per latent dimension.

    Args:
        z_latent: Latent trajectory of shape (T, M).
        warmup_steps: Number of initial timesteps to render in warmup color.

    Returns:
        matplotlib figure with M vertically stacked subplots.
    """
    T, M = z_latent.shape
    fig, axes = plt.subplots(M, 1, figsize=(10, 2 * M), sharex=True)
    if M == 1:
        axes = [axes]
    for i, ax in enumerate(axes):
        _plot_with_warmup(
            ax,
            z_latent[:, i],
            warmup_steps,
            gt=False,
            latent=True,
            show_legend=i == 0,
        )
        if warmup_steps > 0 and warmup_steps < T:
            ax.axvline(warmup_steps, color="k", linestyle="--", linewidth=0.5, alpha=0.5)
        ax.set_ylabel(f"$z_{{{i}}}$")
        if i == 0:
            ax.legend(loc="upper right")
    axes[-1].set_xlabel("Time step")
    fig.suptitle("Latent Time Traces")
    fig.tight_layout()
    return fig


def plot_trajectory_traces_overlay(
    ground_truth: np.ndarray,
    model_output: np.ndarray,
    max_dims: int = 6,
    warmup_steps: int = 0,
) -> plt.Figure:
    """Plot overlaid 1D traces (ground truth vs model output) per dimension.

    Args:
        ground_truth: Ground truth trajectory of shape (T, D).
        model_output: Model-generated trajectory of shape (T, D).
        max_dims: Maximum number of dimensions to plot (default: 6).
        warmup_steps: Number of initial timesteps to render as warmup segments.

    Returns:
        matplotlib figure with up to max_dims stacked subplots.
    """
    if ground_truth.ndim != 2 or model_output.ndim != 2:
        raise ValueError("ground_truth and model_output must be 2D arrays (T, D)")
    if ground_truth.shape != model_output.shape:
        raise ValueError("ground_truth and model_output must have matching shape")

    _, D = ground_truth.shape
    n_dims = max(1, min(D, int(max_dims)))

    fig, axes = plt.subplots(n_dims, 1, figsize=(10, 2 * n_dims), sharex=True)
    if n_dims == 1:
        axes = [axes]

    for i, ax in enumerate(axes):
        show = i == 0
        _plot_with_warmup(
            ax,
            ground_truth[:, i],
            warmup_steps,
            gt=True,
            show_legend=show,
        )
        _plot_with_warmup(
            ax,
            model_output[:, i],
            warmup_steps,
            gt=False,
            show_legend=show,
        )
        ax.set_ylabel(f"dim {i}")
        if show:
            ax.legend(loc="upper right")

    axes[-1].set_xlabel("Time step")
    fig.suptitle("Trajectory Traces (1D Overlay)")
    fig.tight_layout()
    return fig


def plot_model_params(
    params: Dict[str, np.ndarray],
    hlines: Optional[Dict[str, float]] = None,
) -> plt.Figure:
    """Plot model parameters: bar charts for 1-D, heatmaps for 2-D.

    Args:
        params: Dict mapping parameter name to numpy array.
        hlines: Optional dict mapping parameter name to y-value for a
                horizontal reference line (only drawn on 1-D bar charts).

    Returns:
        matplotlib figure with one subplot per parameter.
    """
    n = len(params)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, (name, val) in zip(axes, params.items()):
        if val.ndim == 1:
            ax.bar(range(len(val)), val)
            if hlines and name in hlines:
                ax.axhline(y=hlines[name], color="r", linestyle="--")
            ax.set_title(name)
            ax.set_xlabel("Index")
        else:
            im = ax.imshow(val, aspect="auto", cmap="RdBu_r")
            ax.set_title(name)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.suptitle("Model Parameters")
    fig.tight_layout()
    return fig
