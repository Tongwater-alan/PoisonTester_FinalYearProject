import os
import numpy as np
import matplotlib
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib import ticker as mticker

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt


FIGURE_BG = "#f8fafc"
AXES_BG = "#ffffff"
TEXT_COLOR = "#0f172a"
MUTED_COLOR = "#475569"
GRID_COLOR = "#cbd5e1"
PALETTE = {
    "baseline": "#94a3b8",
    "attacked": "#2563eb",
    "defended": "#10b981",
    "secondary": "#f59e0b",
    "danger": "#dc2626",
    "curve": "#7c3aed",
}


def _flatten_axes(axes):
    if isinstance(axes, np.ndarray):
        return axes.reshape(-1).tolist()
    if isinstance(axes, (list, tuple)):
        return list(axes)
    return [axes]


def _style_figure(fig, axes) -> None:
    fig.patch.set_facecolor(FIGURE_BG)
    for ax in _flatten_axes(axes):
        ax.set_facecolor(AXES_BG)
        ax.grid(axis="y", linestyle="--", linewidth=0.8, color=GRID_COLOR, alpha=0.65)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color(GRID_COLOR)
        ax.spines["bottom"].set_color(GRID_COLOR)
        ax.tick_params(axis="both", colors=MUTED_COLOR, labelsize=9)


def _style_rate_axis(ax, title: str, ylabel: str = "Rate") -> None:
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_ylabel(ylabel, fontsize=10, color=MUTED_COLOR)
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))


def _style_count_axis(ax, title: str, ylabel: str = "Count") -> None:
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_ylabel(ylabel, fontsize=10, color=MUTED_COLOR)


def _bar_palette(num_values: int) -> list[str]:
    colors = [PALETTE["baseline"], PALETTE["attacked"], PALETTE["defended"]]
    return colors[: max(0, int(num_values))]


def _annotate_rate_bars(ax) -> None:
    for container in ax.containers:
        values = [float(value) for value in container.datavalues]
        labels = [f"{value:.2f}" for value in values]
        ax.bar_label(container, labels=labels, padding=3, fontsize=8, color=TEXT_COLOR)


def _annotate_count_bars(ax) -> None:
    for container in ax.containers:
        values = [int(round(float(value))) for value in container.datavalues]
        labels = [str(value) for value in values]
        ax.bar_label(container, labels=labels, padding=3, fontsize=8, color=TEXT_COLOR)


def _save_figure(fig, out_path: str) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=FIGURE_BG)
    plt.close(fig)


def plot_activation_cluster_scatter(
    out_path: str,
    *,
    reduced_points: np.ndarray,
    cluster_ids: np.ndarray,
    assigned_clean: np.ndarray,
    class_index: int,
    class_label: int | None = None,
    reduce_method: str = "PCA",
    cluster_analysis: str = "smaller",
    suspicious_clusters: list[int] | None = None,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    points = np.asarray(reduced_points, dtype=np.float32)
    clusters = np.asarray(cluster_ids, dtype=np.int64).reshape(-1)
    clean_flags = np.asarray(assigned_clean, dtype=np.int64).reshape(-1)
    suspicious_cluster_ids = sorted({int(value) for value in list(suspicious_clusters or [])})

    fig, ax = plt.subplots(figsize=(6.0, 4.8))
    _style_figure(fig, ax)

    if points.size == 0 or clusters.size == 0 or clean_flags.size == 0:
        ax.text(0.5, 0.5, "No activation clustering data", ha="center", va="center", color=MUTED_COLOR)
        ax.set_axis_off()
        _save_figure(fig, out_path)
        return

    if points.ndim == 1:
        points = points.reshape(-1, 1)
    if points.shape[0] != clusters.shape[0] or points.shape[0] != clean_flags.shape[0]:
        raise ValueError("Activation clustering arrays must share the same sample count.")

    x_values = points[:, 0]
    y_values = points[:, 1] if points.shape[1] >= 2 else np.zeros(points.shape[0], dtype=np.float32)
    cluster_labels = sorted({int(value) for value in clusters.tolist()})
    color_map = plt.get_cmap("tab10", max(1, len(cluster_labels)))
    cluster_to_color = {
        cluster_label: color_map(color_index % color_map.N)
        for color_index, cluster_label in enumerate(cluster_labels)
    }

    for cluster_label in cluster_labels:
        cluster_mask = clusters == int(cluster_label)
        suspicious_mask = cluster_mask & (clean_flags == 0)
        clean_mask = cluster_mask & (clean_flags != 0)
        color = cluster_to_color[cluster_label]

        if np.any(clean_mask):
            ax.scatter(
                x_values[clean_mask],
                y_values[clean_mask],
                s=28,
                marker="o",
                c=[color],
                edgecolors="white",
                linewidths=0.5,
                alpha=0.82,
            )
        if np.any(suspicious_mask):
            ax.scatter(
                x_values[suspicious_mask],
                y_values[suspicious_mask],
                s=54,
                marker="X",
                c=[color],
                edgecolors=TEXT_COLOR,
                linewidths=0.7,
                alpha=0.95,
            )

    label_suffix = f" | label={int(class_label)}" if class_label is not None else ""
    suspicious_text = (
        ", ".join(str(cluster_id) for cluster_id in suspicious_cluster_ids)
        if suspicious_cluster_ids
        else "none"
    )
    ax.set_title(
        f"Activation Clusters: class {int(class_index)}{label_suffix}",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=10,
    )
    ax.set_xlabel(f"{str(reduce_method).upper()} component 1", fontsize=10, color=MUTED_COLOR)
    ax.set_ylabel(
        f"{str(reduce_method).upper()} component {2 if points.shape[1] >= 2 else 1}",
        fontsize=10,
        color=MUTED_COLOR,
    )
    ax.text(
        0.02,
        0.98,
        f"analysis={cluster_analysis} | suspicious clusters={suspicious_text}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        color=MUTED_COLOR,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ffffff", "edgecolor": GRID_COLOR, "alpha": 0.95},
    )

    cluster_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            label=f"cluster {cluster_label}",
            markerfacecolor=cluster_to_color[cluster_label],
            markeredgecolor=cluster_to_color[cluster_label],
            markersize=7,
        )
        for cluster_label in cluster_labels
    ]
    status_handles = [
        Line2D([0], [0], marker="o", color="none", label="assigned clean", markerfacecolor="#94a3b8", markeredgecolor="white", markersize=7),
        Line2D([0], [0], marker="X", color="none", label="assigned suspicious", markerfacecolor="#94a3b8", markeredgecolor=TEXT_COLOR, markersize=8),
    ]
    legend = ax.legend(
        handles=cluster_handles + status_handles,
        loc="best",
        frameon=False,
        fontsize=8.5,
        ncol=1,
    )
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    _save_figure(fig, out_path)


def _plot_metric_panel(
    out_path: str,
    *,
    labels: list[str],
    values: list[float],
    title: str,
    ylabel: str = "Rate",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    bars = ax.bar(labels, values, color=_bar_palette(len(values)), width=0.62, edgecolor="none")
    _style_figure(fig, ax)
    _style_rate_axis(ax, title, ylabel=ylabel)
    _annotate_rate_bars(ax)
    ax.margins(x=0.08)
    _save_figure(fig, out_path)


def plot_metrics_split(
    accuracy_out_path: str,
    secondary_out_path: str,
    baseline_acc: float,
    attacked_acc: float,
    defended_acc: float,
    baseline_asr: float,
    attacked_asr: float,
    defended_asr: float,
    secondary_metric_title: str = "ASR (triggered test)",
    include_defended: bool = True,
) -> None:
    labels = ["baseline", "attacked", "defended"] if include_defended else ["baseline", "attacked"]
    acc = [baseline_acc, attacked_acc, defended_acc] if include_defended else [baseline_acc, attacked_acc]
    asr = [baseline_asr, attacked_asr, defended_asr] if include_defended else [baseline_asr, attacked_asr]

    _plot_metric_panel(
        accuracy_out_path,
        labels=labels,
        values=acc,
        title="Clean Accuracy (test)",
        ylabel="Accuracy",
    )
    _plot_metric_panel(
        secondary_out_path,
        labels=labels,
        values=asr,
        title=str(secondary_metric_title),
        ylabel="Attack metric",
    )


def plot_metrics_bar(out_path: str, baseline_acc: float, attacked_acc: float, defended_acc: float,
                     baseline_asr: float, attacked_asr: float, defended_asr: float,
                     secondary_metric_title: str = "ASR (triggered test)",
                     include_defended: bool = True) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    labels = ["baseline", "attacked", "defended"] if include_defended else ["baseline", "attacked"]
    acc = [baseline_acc, attacked_acc, defended_acc] if include_defended else [baseline_acc, attacked_acc]
    asr = [baseline_asr, attacked_asr, defended_asr] if include_defended else [baseline_asr, attacked_asr]

    fig, ax = plt.subplots(1, 2, figsize=(10.2, 4.2))
    fig.suptitle("Performance Overview", fontsize=15, fontweight="bold", color=TEXT_COLOR, y=1.02)

    ax[0].bar(labels, acc, color=_bar_palette(len(acc)), width=0.62, edgecolor="none")
    ax[1].bar(labels, asr, color=_bar_palette(len(asr)), width=0.62, edgecolor="none")

    _style_figure(fig, ax)
    _style_rate_axis(ax[0], "Clean Accuracy (test)", ylabel="Accuracy")
    _style_rate_axis(ax[1], str(secondary_metric_title), ylabel="Attack metric")
    _annotate_rate_bars(ax[0])
    _annotate_rate_bars(ax[1])

    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=FIGURE_BG)
    plt.close(fig)


def plot_svm_poisoning_metrics(
    out_path: str,
    *,
    baseline_acc: float,
    poisoned_acc: float,
    baseline_clean_seed_rate: float,
    poisoned_clean_seed_rate: float,
    poisoned_poison_seed_rate: float,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, ax = plt.subplots(1, 3, figsize=(13.5, 4.4))
    fig.suptitle("SVM Poisoning Overview", fontsize=15, fontweight="bold", color=TEXT_COLOR, y=1.02)

    ax[0].bar(["baseline", "poisoned"], [baseline_acc, poisoned_acc], color=[PALETTE["baseline"], PALETTE["attacked"]], width=0.62, edgecolor="none")
    ax[1].bar(
        ["baseline", "poisoned"],
        [baseline_clean_seed_rate, poisoned_clean_seed_rate],
        color=[PALETTE["baseline"], PALETTE["secondary"]],
        width=0.62,
        edgecolor="none",
    )
    ax[2].bar(["poisoned"], [poisoned_poison_seed_rate], color=[PALETTE["defended"]], width=0.62, edgecolor="none")

    _style_figure(fig, ax)
    _style_rate_axis(ax[0], "Clean Accuracy (test)", ylabel="Accuracy")
    _style_rate_axis(ax[1], "Target Rate on Clean Seed Points", ylabel="Target rate")
    _style_rate_axis(ax[2], "Target Rate on Poison Points", ylabel="Target rate")
    _annotate_rate_bars(ax[0])
    _annotate_rate_bars(ax[1])
    _annotate_rate_bars(ax[2])

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor=FIGURE_BG)
    plt.close(fig)

def plot_roc(out_path: str, roc_dicts: list[dict], title: str = "ROC (defenses)") -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _style_figure(fig, ax)
    has_valid_curve = False
    curve_colors = [PALETTE["attacked"], PALETTE["curve"], PALETTE["defended"], PALETTE["secondary"], PALETTE["danger"]]
    for rd in roc_dicts:
        name = rd.get("name", "defense")
        fpr = rd.get("fpr", [])
        tpr = rd.get("tpr", [])
        auc = rd.get("auc", None)
        if fpr and tpr:
            has_valid_curve = True
            color = curve_colors[(len(ax.lines)) % len(curve_colors)]
            ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})" if auc is not None else name, linewidth=2.2, color=color)

    if not has_valid_curve:
        ax.text(0.5, 0.5, "No ROC data", ha="center", va="center")
        ax.set_axis_off()
        _save_figure(fig, out_path)
        return

    ax.plot([0, 1], [0, 1], "--", color=GRID_COLOR, linewidth=1.2, label="Chance")
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_xlabel("False Positive Rate", fontsize=10, color=MUTED_COLOR)
    ax.set_ylabel("True Positive Rate", fontsize=10, color=MUTED_COLOR)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, linestyle="--", linewidth=0.8, color=GRID_COLOR, alpha=0.65)
    legend = ax.legend(loc="lower right", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)
    _save_figure(fig, out_path)

def plot_reject_vs_drop(out_path: str, reject_rates: list[float], acc_drops: list[float]) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.8, 4.2))
    _style_figure(fig, ax)
    ax.plot(reject_rates, acc_drops, marker="o", markersize=7, linewidth=2.2, color=PALETTE["attacked"])
    ax.set_title("Reject Rate vs Accuracy Drop", fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_xlabel("Reject rate", fontsize=10, color=MUTED_COLOR)
    ax.set_ylabel("Accuracy drop", fontsize=10, color=MUTED_COLOR)
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.xaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(xmax=1.0, decimals=0))
    for x_value, y_value in zip(reject_rates, acc_drops):
        ax.annotate(f"({x_value:.2f}, {y_value:.2f})", (x_value, y_value), textcoords="offset points", xytext=(6, 8), fontsize=8, color=MUTED_COLOR)
    _save_figure(fig, out_path)


def plot_defense_effect(out_path: str, rows: list[dict], title: str = "Defense effect") -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    _style_figure(fig, ax)

    valid_rows = [row for row in rows if isinstance(row, dict) and row.get("name")]
    if not valid_rows:
        ax.text(0.5, 0.5, "No defense-effect data", ha="center", va="center")
        ax.set_axis_off()
        _save_figure(fig, out_path)
        return

    labels = [str(row.get("name", "defense")) for row in valid_rows]
    tp = np.array([int(row.get("true_positives", 0)) for row in valid_rows], dtype=np.int64)
    fp = np.array([int(row.get("false_positives", 0)) for row in valid_rows], dtype=np.int64)
    fn = np.array([int(row.get("false_negatives", 0)) for row in valid_rows], dtype=np.int64)

    x = np.arange(len(labels), dtype=np.float32)
    width = 0.24

    ax.bar(x - width, tp, width=width, label="TP", color=PALETTE["defended"], edgecolor="none")
    ax.bar(x, fp, width=width, label="FP", color=PALETTE["secondary"], edgecolor="none")
    ax.bar(x + width, fn, width=width, label="FN", color=PALETTE["danger"], edgecolor="none")
    _style_count_axis(ax, "", ylabel="Count")
    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10, loc="left")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    legend = ax.legend(loc="upper right", bbox_to_anchor=(1.0, 1.1), ncol=1, frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    ymax = int(max(np.max(tp), np.max(fp), np.max(fn), 0))
    ax.set_ylim(0, max(1, int(np.ceil(ymax * 1.15))))
    _annotate_count_bars(ax)

    _save_figure(fig, out_path)


def plot_retraining_losses(
    out_path: str,
    *,
    attack_history: list[dict] | None,
    defense_history: list[dict] | None,
    title: str = "Retraining Loss",
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    attack_points = [row for row in list(attack_history or []) if isinstance(row, dict) and row.get("epoch") is not None and row.get("loss") is not None]
    defense_points = [row for row in list(defense_history or []) if isinstance(row, dict) and row.get("epoch") is not None and row.get("loss") is not None]

    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    _style_figure(fig, ax)

    if not attack_points and not defense_points:
        ax.text(0.5, 0.5, "No retraining loss data", ha="center", va="center", color=MUTED_COLOR)
        ax.set_axis_off()
        _save_figure(fig, out_path)
        return

    if attack_points:
        attack_epochs = [int(row["epoch"]) for row in attack_points]
        attack_losses = [float(row["loss"]) for row in attack_points]
        ax.plot(
            attack_epochs,
            attack_losses,
            marker="o",
            markersize=5.5,
            linewidth=2.2,
            color=PALETTE["attacked"],
            label="Attack retrain loss",
        )

    if defense_points:
        defense_epochs = [int(row["epoch"]) for row in defense_points]
        defense_losses = [float(row["loss"]) for row in defense_points]
        ax.plot(
            defense_epochs,
            defense_losses,
            marker="o",
            markersize=5.5,
            linewidth=2.2,
            color=PALETTE["defended"],
            label="Defense retrain loss",
        )

    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_xlabel("Epoch", fontsize=10, color=MUTED_COLOR)
    ax.set_ylabel("Loss", fontsize=10, color=MUTED_COLOR)
    ax.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))
    ax.margins(x=0.04)
    legend = ax.legend(loc="best", frameon=False, fontsize=9)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)
    _save_figure(fig, out_path)


def plot_svm_decision_boundary(
    out_path: str,
    *,
    model,
    clean_x: np.ndarray,
    clean_y: np.ndarray,
    poison_x: np.ndarray | None = None,
    poison_y: np.ndarray | None = None,
    title: str = "Poisoned SVM Decision Boundary",
) -> None:
    clean_x_arr = np.asarray(clean_x, dtype=np.float32)
    clean_y_arr = np.asarray(clean_y, dtype=np.int64).reshape(-1)
    poison_x_arr = np.asarray(poison_x, dtype=np.float32) if poison_x is not None else np.empty((0, 2), dtype=np.float32)
    poison_y_arr = np.asarray(poison_y, dtype=np.int64).reshape(-1) if poison_y is not None else np.empty((0,), dtype=np.int64)

    if clean_x_arr.ndim != 2 or clean_x_arr.shape[1] != 2:
        raise ValueError(f"SVM decision boundary plotting requires 2D features, got shape={clean_x_arr.shape}.")
    if poison_x_arr.size and (poison_x_arr.ndim != 2 or poison_x_arr.shape[1] != 2):
        raise ValueError(f"Poison point plotting requires 2D features, got shape={poison_x_arr.shape}.")

    all_x = clean_x_arr if poison_x_arr.size == 0 else np.vstack([clean_x_arr, poison_x_arr])
    x_min, x_max = float(np.min(all_x[:, 0])), float(np.max(all_x[:, 0]))
    y_min, y_max = float(np.min(all_x[:, 1])), float(np.max(all_x[:, 1]))
    x_pad = max(0.3, (x_max - x_min) * 0.12)
    y_pad = max(0.3, (y_max - y_min) * 0.12)

    xx, yy = np.meshgrid(
        np.linspace(x_min - x_pad, x_max + x_pad, 240),
        np.linspace(y_min - y_pad, y_max + y_pad, 240),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid_pred = np.asarray(model.predict(grid)).reshape(xx.shape)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    _style_figure(fig, ax)

    region_cmap = ListedColormap(["#e0ecff", "#fee2e2"])
    ax.contourf(xx, yy, grid_pred, levels=np.linspace(-0.5, 1.5, 3), cmap=region_cmap, alpha=0.6)

    class_styles = {
        0: {"color": "#2563eb", "label": "Clean class 0"},
        1: {"color": "#dc2626", "label": "Clean class 1"},
    }
    for class_id, style in class_styles.items():
        mask = clean_y_arr == class_id
        if not np.any(mask):
            continue
        ax.scatter(
            clean_x_arr[mask, 0],
            clean_x_arr[mask, 1],
            s=28,
            c=style["color"],
            marker="o",
            edgecolors="white",
            linewidths=0.5,
            alpha=0.9,
            label=style["label"],
        )

    if poison_x_arr.size:
        for class_id, style in class_styles.items():
            mask = poison_y_arr == class_id
            if not np.any(mask):
                continue
            ax.scatter(
                poison_x_arr[mask, 0],
                poison_x_arr[mask, 1],
                s=78,
                c=style["color"],
                marker="X",
                edgecolors="#0f172a",
                linewidths=0.8,
                alpha=0.95,
                label=f"Poison class {class_id}",
            )

    if hasattr(model, "decision_function"):
        try:
            decision = np.asarray(model.decision_function(grid)).reshape(xx.shape)
            ax.contour(xx, yy, decision, levels=[-1.0, 0.0, 1.0], colors=["#94a3b8", "#0f172a", "#94a3b8"], linestyles=["--", "-", "--"], linewidths=[1.0, 1.6, 1.0])
        except Exception:
            pass

    ax.set_title(title, fontsize=12.5, fontweight="bold", color=TEXT_COLOR, pad=10)
    ax.set_xlabel("Feature 1", fontsize=10, color=MUTED_COLOR)
    ax.set_ylabel("Feature 2", fontsize=10, color=MUTED_COLOR)
    ax.legend(loc="best", frameon=False, fontsize=8.8, ncol=2)
    _save_figure(fig, out_path)


def plot_spectral_signature_heatmap(
    out_path: str,
    *,
    vector: np.ndarray,
    class_index: int,
    class_label: int | None = None,
    layer_name: str | None = None,
    feature_dim: int | None = None,
    top_singular_value: float | None = None,
) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    vector_arr = np.asarray(vector, dtype=np.float32).reshape(1, -1)
    fig_width = min(12.0, max(6.2, vector_arr.shape[1] / 48.0))
    fig, ax = plt.subplots(figsize=(fig_width, 2.6))
    _style_figure(fig, ax)
    ax.grid(False)

    if vector_arr.size == 0:
        ax.text(0.5, 0.5, "No spectral signature data", ha="center", va="center", color=MUTED_COLOR)
        ax.set_axis_off()
        _save_figure(fig, out_path)
        return

    max_abs = float(np.max(np.abs(vector_arr))) if vector_arr.size else 0.0
    color_limit = max(max_abs, 1e-6)
    image = ax.imshow(vector_arr, aspect="auto", cmap="coolwarm", vmin=-color_limit, vmax=color_limit)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    colorbar.ax.tick_params(labelsize=8, colors=MUTED_COLOR)
    colorbar.outline.set_edgecolor(GRID_COLOR)

    label_suffix = f" | label={int(class_label)}" if class_label is not None else ""
    layer_suffix = f" | layer={layer_name}" if layer_name else ""
    ax.set_title(
        f"Top Singular Vector: class {int(class_index)}{label_suffix}{layer_suffix}",
        fontsize=12.5,
        fontweight="bold",
        color=TEXT_COLOR,
        pad=10,
    )
    ax.set_xlabel("Flattened feature dimension", fontsize=10, color=MUTED_COLOR)
    ax.set_yticks([0])
    ax.set_yticklabels(["vector"], color=MUTED_COLOR, fontsize=8.5)
    ax.tick_params(axis="x", colors=MUTED_COLOR, labelsize=8)
    ax.text(
        0.02,
        0.98,
        f"feature_dim={int(feature_dim or vector_arr.shape[1])} | sigma1={float(top_singular_value or 0.0):.4f}",
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        color=MUTED_COLOR,
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#ffffff", "edgecolor": GRID_COLOR, "alpha": 0.95},
    )
    _save_figure(fig, out_path)