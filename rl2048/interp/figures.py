"""Figures for the interpretability phase (H1-H4).

Same rule as rl2048.report, and for the same reason: nothing here knows a number. Every
figure is drawn from the records the analyses in this package returned, so a plot and the
JSON beside it cannot disagree about what was measured. The style follows the results
figures too: one plain matplotlib axes per question, no decoration, and everything written
to disk rather than shown.

Each function returns the path it wrote, or None when the records it was given hold nothing
to plot, which is what lets the runner draw whatever exists without checking first.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")  # figures are written to disk, never shown, so no GUI backend

import matplotlib.pyplot as plt

# What each algorithm's H1 metric is called on an axis label. PPO has a policy to compare
# distributions of; TD has a scalar, so its metric is whether the greedy decision follows
# the transform.
EQUIVARIANCE_METRIC_LABELS = {
    "mean_kl": "mean KL(policy(g s) || g policy(s))",
    "decision_agreement_tie_tolerant": "greedy decision agreement under g",
}


def equivariance_metric_key(records):
    """The H1 metric a set of records carries: the policy KL for PPO, agreement for TD."""
    return "mean_kl" if "mean_kl" in records[0] else "decision_agreement_tie_tolerant"


def head_set_label(heads):
    """Short name for an ablated head set: L2H1, or L2H1+L3H0 for a combination."""
    return "+".join(f"L{layer}H{head}" for layer, head in heads) or "none"


def probe_passed(record):
    """Whether a probe record cleared the pre-registered bar: CI excludes zero, right sign."""
    causal = record.get("causal")
    return bool(causal and causal["validated"] and causal["direction_as_predicted"])


def _grid(n_panels):
    """Rows and columns for a panel grid that stays roughly square."""
    cols = int(np.ceil(np.sqrt(n_panels)))
    return int(np.ceil(n_panels / cols)), cols


def _layer_position_matrix(records):
    """(n_layers, n_positions) of recovered fractions from per-cell patch records."""
    layers = sorted({r["layer"] for r in records})
    positions = sorted({r["position"] for r in records})
    matrix = np.full((len(layers), len(positions)), np.nan)
    for record in records:
        matrix[layers.index(record["layer"]), positions.index(record["position"])] = \
            record["recovered_fraction"]
    return matrix, layers, positions


def plot_equivariance_over_training(records, out_path):
    """H1 against training progress, one line per D4 element.

    The pre-registration asks for this longitudinally because the interesting question is
    not only whether the trained network is equivariant but whether it became so while
    learning to play, having been given no symmetry augmentation and no architectural
    symmetry to lean on. The identity element is on the plot as the plumbing check: it sits
    at zero error (or perfect agreement) at every checkpoint by construction, and anything
    else means the measurement is broken rather than that the network is interesting.
    """
    if not records:
        return None
    key = equivariance_metric_key(records)
    by_element = {}
    for record in records:
        by_element.setdefault(record["element"], []).append(record)

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (element, rows) in enumerate(sorted(by_element.items())):
        rows = sorted(rows, key=lambda r: r["env_steps"])
        ax.plot([r["env_steps"] for r in rows], [r[key] for r in rows],
                marker="o", markersize=3, linewidth=1.3, color=f"C{i}", label=element)
    if len({r["env_steps"] for r in records}) > 1:
        ax.set_xscale("log")
    ax.set_xlabel("env steps")
    ax.set_ylabel(EQUIVARIANCE_METRIC_LABELS[key])
    ax.set_title("D4 equivariance across training checkpoints")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_localization_heatmap(panels, out_path, title, value_label="recovered fraction",
                              vmax=1.0):
    """Recovered fraction per layer and board cell, one small heatmap per element or suite.

    panels is {label: [per-cell records]}. Rows are layers and columns are the sixteen cells
    in row-major order, so a bright cell says the network is carrying the feature there and
    a dark one says it is not. This is the granularity the pre-registration asks
    localization to be measured at, because the whole-layer patch is flat by construction
    and says nothing about where anything lives.

    The colour scale is always shared across the panels of one figure, which is what makes
    them comparable to each other, and always starts at zero. vmax=1.0, the default, reads
    the fraction against the whole gap there was to recover, and cells outside 0..1 saturate
    rather than rescaling everything else. vmax=None instead spans the figure's own data,
    for a suite where nothing comes close to full recovery and a fixed scale would render
    every panel as one flat dark block; the title then says so, because two heatmaps drawn
    on different scales must not be read against each other. The exact values are in the
    JSON beside the figure either way.
    """
    if not panels:
        return None
    scaled_to_data = vmax is None
    if scaled_to_data:
        values = [r["recovered_fraction"] for records in panels.values() for r in records
                  if np.isfinite(r["recovered_fraction"])]
        vmax = max(values) if values else 1.0
        title = f"{title}\ncolour scale spans this figure's range, 0 to {vmax:.2f}"
    rows, cols = _grid(len(panels))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 2.6 * rows), squeeze=False,
                             constrained_layout=True)
    image = None
    for ax, (label, records) in zip(axes.ravel(), panels.items()):
        matrix, layers, positions = _layer_position_matrix(records)
        image = ax.imshow(matrix, aspect="auto", vmin=0.0, vmax=vmax, cmap="viridis")
        ax.set_title(label, fontsize=9)
        ax.set_xticks(range(len(positions)))
        ax.set_xticklabels(positions, fontsize=5)
        ax.set_yticks(range(len(layers)))
        ax.set_yticklabels(layers, fontsize=7)
        ax.set_xlabel("board cell", fontsize=8)
        ax.set_ylabel("layer", fontsize=8)
    for ax in axes.ravel()[len(panels):]:
        ax.axis("off")
    if image is not None:
        fig.colorbar(image, ax=axes, label=value_label, fraction=0.03)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_probe_accuracy_by_layer(records, out_path):
    """Held-out probe score per layer, with the causal verdict marked on every point.

    A filled marker is a probe whose intervention moved the declared readout the predicted
    way with a bootstrap CI excluding zero, which is the only kind the pre-registration lets
    count as a finding. A hollow marker is a feature that decodes but does not steer, and it
    is on the same axes precisely so it cannot be dropped quietly: that gap between reading
    and using is the whole point of validating a probe rather than trusting it.

    The dotted line under each feature is what a probe that ignored the activations would
    score, since accuracy against an unbalanced target is not evidence on its own.
    """
    by_feature = {}
    for record in records:
        by_feature.setdefault(record["feature"], []).append(record)
    if not by_feature:
        return None

    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (feature, rows) in enumerate(sorted(by_feature.items())):
        rows = sorted(rows, key=lambda r: r["layer"])
        layers = [r["layer"] for r in rows]
        color = f"C{i}"
        ax.plot(layers, [r["test_score"] for r in rows], color=color, linewidth=1.5,
                label=feature)
        ax.plot(layers, [r["baseline_score"] for r in rows], color=color, linewidth=0.8,
                linestyle=":")
        for record in rows:
            ax.plot([record["layer"]], [record["test_score"]], marker="o", markersize=8,
                    color=color, markerfacecolor=color if probe_passed(record) else "white")

    ax.set_xticks(sorted({r["layer"] for r in records}))
    ax.set_xlabel("layer")
    ax.set_ylabel("held-out probe score (R^2 or accuracy)")
    ax.set_title("Feature probes by layer\n"
                 "filled: intervention CI excludes zero; dotted: feature-blind baseline")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_head_ablation(records, out_path):
    """Play-strength drop per ablated head set, with bootstrap CI whiskers.

    The drop is the paired difference against the unablated network on the same game seeds,
    so a bar is what removing that head cost in games actually played rather than what it
    did to a proxy. Bars whose CI excludes zero are filled dark: under the pre-registration
    those are the only heads whose attention pattern may be discussed at all.
    """
    if not records:
        return None
    drops = np.asarray([r["score_drop"] for r in records], dtype=np.float64)
    lows = np.asarray([r["score_drop_ci95"][0] for r in records], dtype=np.float64)
    highs = np.asarray([r["score_drop_ci95"][1] for r in records], dtype=np.float64)
    colors = ["tab:red" if r["significant"] else "tab:gray" for r in records]

    fig, ax = plt.subplots(figsize=(max(7.0, 0.45 * len(records) + 2.0), 5))
    positions = np.arange(len(records))
    ax.bar(positions, drops, color=colors, alpha=0.85)
    ax.errorbar(positions, drops, yerr=[drops - lows, highs - drops], fmt="none",
                ecolor="black", capsize=3, linewidth=1)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels([head_set_label(r["heads"]) for r in records], rotation=90, fontsize=7)
    ax.set_xlabel(f"ablated head set ({records[0]['n_games']} games each, paired seeds)")
    ax.set_ylabel("mean score drop vs unablated (95% bootstrap CI)")
    ax.set_title("Head ablation scored by play strength\n"
                 "filled: drop CI excludes zero")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
