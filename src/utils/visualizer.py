"""
Visualization Module
Creates plots for model evaluation and algorithm comparison.
"""

import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
from typing import Dict, List, Optional


# ── Consistent styling ──
PALETTE = {
    "merge_sort": "#6366f1",    # Indigo
    "quick_sort": "#f43f5e",    # Rose
    "insertion_sort": "#10b981", # Emerald
    "timsort": "#f59e0b",       # Amber
}
sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor": "#1e293b",
    "axes.edgecolor": "#334155",
    "text.color": "#e2e8f0",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#94a3b8",
    "ytick.color": "#94a3b8",
    "grid.color": "#334155",
    "font.family": "sans-serif",
})


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: List[str],
    title: str = "Confusion Matrix",
) -> plt.Figure:
    """Render a styled confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(8, 6))

    display_classes = [c.replace("_", " ").title() for c in classes]
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="magma",
        xticklabels=display_classes,
        yticklabels=display_classes,
        ax=ax,
        linewidths=0.5,
        linecolor="#1e293b",
        cbar_kws={"label": "Count"},
    )
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    return fig


def plot_feature_importance(
    importance: Dict[str, float],
    title: str = "Feature Importance",
) -> plt.Figure:
    """Horizontal bar chart of feature importances."""
    sorted_feats = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    names = [f[0].replace("_", " ").title() for f in sorted_feats]
    values = [f[1] for f in sorted_feats]

    fig, ax = plt.subplots(figsize=(8, 5))

    # Gradient colours
    cmap = plt.cm.viridis
    norm = mcolors.Normalize(vmin=min(values), vmax=max(values))
    colors = [cmap(norm(v)) for v in values]

    bars = ax.barh(names[::-1], values[::-1], color=colors[::-1], edgecolor="#334155", height=0.6)

    for bar, val in zip(bars, values[::-1]):
        ax.text(
            bar.get_width() + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}",
            va="center",
            fontsize=10,
            color="#e2e8f0",
        )

    ax.set_xlabel("Importance", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlim(0, max(values) * 1.2)
    plt.tight_layout()
    return fig


def plot_time_comparison(
    times: Dict[str, float],
    predicted_algo: Optional[str] = None,
    title: str = "Algorithm Time Comparison",
) -> plt.Figure:
    """Bar chart comparing execution times, highlighting the ML pick."""
    algo_names = list(times.keys())
    algo_times = [times[a] * 1000 for a in algo_names]  # Convert to ms
    display_names = [a.replace("_", " ").title() for a in algo_names]

    colors = []
    for a in algo_names:
        if a == predicted_algo:
            colors.append("#22d3ee")  # Cyan highlight
        else:
            colors.append(PALETTE.get(a, "#64748b"))

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(display_names, algo_times, color=colors, edgecolor="#334155", width=0.55)

    for bar, t in zip(bars, algo_times):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(algo_times) * 0.02,
            f"{t:.3f} ms",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="#e2e8f0",
        )

    if predicted_algo:
        ax.legend(
            handles=[plt.Rectangle((0, 0), 1, 1, fc="#22d3ee", edgecolor="#334155")],
            labels=["ML Selected"],
            loc="upper right",
            fontsize=10,
            facecolor="#1e293b",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
        )

    ax.set_ylabel("Time (ms)", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    plt.tight_layout()
    return fig


def plot_bar_array(
    arr: List[int],
    title: str = "Array Step",
    highlight_indices: Optional[List[int]] = None,
) -> plt.Figure:
    """Render a bar chart for a single array state."""
    fig, ax = plt.subplots(figsize=(10, 2.8))
    indices = list(range(len(arr)))
    if highlight_indices is None:
        highlight_indices = []
    colors = ["#22d3ee" if i in highlight_indices else "#6366f1" for i in indices]

    ax.bar(indices, arr, color=colors, edgecolor="#334155", linewidth=0.6)
    if len(arr) <= 30:
        ax.set_xticks(indices)
        ax.set_xticklabels([str(i) for i in indices], rotation=45, fontsize=8)
    else:
        ax.set_xticks([])

    ax.set_xlabel("Index", fontsize=10, fontweight="bold")
    ax.set_ylabel("Value", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, axis="y", color="#334155", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    return fig


def fig_to_bytes(fig: plt.Figure) -> bytes:
    """Convert a matplotlib figure to PNG bytes."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    buf.seek(0)
    plt.close(fig)
    return buf.read()
