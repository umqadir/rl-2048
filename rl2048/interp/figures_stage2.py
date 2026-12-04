"""Figures for the stage 2 circuit analysis.

Same rule as rl2048.interp.figures: nothing here knows a number. Every figure is drawn from
the records the stage 2 analyses returned, so a plot and the JSON beside it cannot disagree
about what was measured. Each function returns the path it wrote, or None when it was handed
nothing to draw.
"""

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt


def head_label(layer, head):
    return f"L{layer}H{head}"


def plot_mean_attention_patterns(summaries, out_path, title):
    """Suite-mean attention pattern of each head, queries down and keys across.

    A row of the image is one query cell's distribution over the sixteen key cells, so a
    bright column is a cell every query reads and a bright diagonal is a head that keeps each
    cell's own content. The scale is shared across panels so the heads are comparable.
    """
    if not summaries:
        return None
    patterns = [np.asarray(s["suite_mean_pattern"]) for s in summaries]
    vmax = max(float(p.max()) for p in patterns)
    cols = min(4, len(summaries))
    rows = int(np.ceil(len(summaries) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.7 * cols, 2.9 * rows), squeeze=False,
                             constrained_layout=True)
    image = None
    for ax, summary, pattern in zip(axes.ravel(), summaries, patterns):
        image = ax.imshow(pattern, vmin=0.0, vmax=vmax, cmap="viridis", aspect="auto")
        ax.set_title(head_label(summary["layer"], summary["head"]), fontsize=9)
        ax.set_xlabel("key cell", fontsize=8)
        ax.set_ylabel("query cell", fontsize=8)
        ax.set_xticks(range(0, 16, 5))
        ax.set_yticks(range(0, 16, 5))
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(summaries):]:
        ax.axis("off")
    if image is not None:
        fig.colorbar(image, ax=axes, label="attention probability", fraction=0.03)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_key_mass_boards(summaries, out_path, title):
    """Where each head reads on the board, as the mean attention mass received per cell."""
    if not summaries:
        return None
    masses = [np.asarray(s["mean_key_mass"]).reshape(4, 4) for s in summaries]
    vmax = max(float(m.max()) for m in masses)
    cols = min(4, len(summaries))
    rows = int(np.ceil(len(summaries) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(2.3 * cols, 2.4 * rows), squeeze=False,
                             constrained_layout=True)
    image = None
    for ax, summary, mass in zip(axes.ravel(), summaries, masses):
        image = ax.imshow(mass, vmin=0.0, vmax=vmax, cmap="magma")
        ax.set_title(head_label(summary["layer"], summary["head"]), fontsize=9)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.tick_params(labelsize=6)
    for ax in axes.ravel()[len(summaries):]:
        ax.axis("off")
    if image is not None:
        fig.colorbar(image, ax=axes, label="mean attention mass received", fraction=0.03)
    fig.suptitle(title)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_score_drops(records, out_path, title, ylabel="mean score drop vs unablated"):
    """Paired score drop per intervention, with bootstrap CI whiskers.

    records carry a label, a drop, a CI and whether that CI excludes zero, which is the only
    thing that decides whether a bar is filled.
    """
    if not records:
        return None
    drops = np.asarray([r["score_drop"] for r in records], dtype=np.float64)
    lows = np.asarray([r["score_drop_ci95"][0] for r in records], dtype=np.float64)
    highs = np.asarray([r["score_drop_ci95"][1] for r in records], dtype=np.float64)
    colors = ["tab:red" if r["significant"] else "tab:gray" for r in records]

    fig, ax = plt.subplots(figsize=(max(7.0, 0.5 * len(records) + 2.0), 5))
    positions = np.arange(len(records))
    ax.bar(positions, drops, color=colors, alpha=0.85)
    ax.errorbar(positions, drops, yerr=[drops - lows, highs - drops], fmt="none",
                ecolor="black", capsize=3, linewidth=1)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(positions)
    ax.set_xticklabels([r["label"] for r in records], rotation=90, fontsize=7)
    ax.set_ylabel(f"{ylabel} (95% bootstrap CI)")
    ax.set_title(title)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_path_shares(records, out_path, title, value_key="decision_flip_share"):
    """Head by receiver heatmap of the share of a head's whole effect one route carries."""
    if not records:
        return None
    heads = sorted({(r["layer"], r["head"]) for r in records})
    receivers = []
    for record in records:
        if record["receiver"] not in receivers:
            receivers.append(record["receiver"])
    matrix = np.full((len(heads), len(receivers)), np.nan)
    for record in records:
        matrix[heads.index((record["layer"], record["head"])),
               receivers.index(record["receiver"])] = record[value_key]

    fig, ax = plt.subplots(figsize=(max(7.0, 0.55 * len(receivers) + 3.0),
                                    0.5 * len(heads) + 2.6))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis", vmin=0.0,
                      vmax=float(np.nanmax(matrix)) if np.isfinite(matrix).any() else 1.0)
    ax.set_xticks(range(len(receivers)))
    ax.set_xticklabels(receivers, rotation=90, fontsize=7)
    ax.set_yticks(range(len(heads)))
    ax.set_yticklabels([head_label(*h) for h in heads], fontsize=8)
    ax.set_xlabel("receiver the head's ablation delta is delivered to")
    fig.colorbar(image, ax=ax, label=value_key.replace("_", " "), fraction=0.04)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_value_lens(lens_records, play_records, out_path, title):
    """How well the readout applied at each depth matches the network, and how it plays.

    Two panels on one figure because the pair is the point: agreement in value units on the
    left, mean game score of the policy that acts on that lens on the right.
    """
    if not lens_records:
        return None
    depths = [r["depth"] for r in lens_records]
    labels = [r["label"] for r in lens_records]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    axes[0].plot(depths, [r["r2_vs_final"] for r in lens_records], marker="o", color="C0",
                 label="R^2 against the final value")
    axes[0].plot(depths, [r["decision_agreement"] for r in lens_records], marker="s", color="C1",
                 label="greedy decision agreement")
    axes[0].set_xticks(depths)
    axes[0].set_xticklabels(labels, rotation=45, fontsize=8)
    axes[0].set_ylabel("agreement with the full network")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[0].set_title("value lens by depth")

    if play_records:
        play_depths = [r["depth"] for r in play_records]
        means = np.asarray([r["mean_score"] for r in play_records], dtype=np.float64)
        lows = np.asarray([r["mean_score_ci95"][0] for r in play_records], dtype=np.float64)
        highs = np.asarray([r["mean_score_ci95"][1] for r in play_records], dtype=np.float64)
        axes[1].errorbar(play_depths, means, yerr=[means - lows, highs - means], fmt="o-",
                         color="C2", capsize=3)
        axes[1].set_xticks(play_depths)
        axes[1].set_xticklabels([r["label"] for r in play_records], rotation=45, fontsize=8)
        axes[1].set_ylabel("mean game score (95% bootstrap CI)")
        axes[1].grid(alpha=0.3)
        axes[1].set_title("playing on the lens")
    else:
        axes[1].axis("off")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_propagation_by_layer(records, out_path, title):
    """Locality and readout gain of a single-cell residual patch, per layer.

    Locality is the share of the induced change in the final residual stream that stays in
    the patched cell; readout gain is how much the value output moves per unit of patch size.
    Together they say how efficiently a patch at that depth reaches the readout, which is
    what a per-cell patching result has to be read against.
    """
    if not records:
        return None
    layers = [r["layer"] for r in records]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, label in ((axes[0], "locality", "share of the change that stays in the cell"),
                           (axes[1], "readout_gain", "|value change| per unit patch norm")):
        means = np.asarray([r[key]["mean"] for r in records], dtype=np.float64)
        lows = np.asarray([r[key]["ci95"][0] for r in records], dtype=np.float64)
        highs = np.asarray([r[key]["ci95"][1] for r in records], dtype=np.float64)
        ax.errorbar(layers, means, yerr=[means - lows, highs - means], fmt="o-", capsize=3,
                    color="C0")
        ax.set_xticks(layers)
        ax.set_xlabel("layer the cell was patched at")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
