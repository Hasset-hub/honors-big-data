"""Figures for the annotation analysis."""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd

from honors.annotations.load import WINDOWS
from honors.common.plotting import DIVERGING, INK_2, SEQUENTIAL, SERIES, diverging_norm, plt, style


def class_distribution(dist: pd.DataFrame, metrics: dict, out: pathlib.Path) -> None:
    style()
    kept = dist[dist.label_status == "kept"].sort_values("count")
    fig, ax = plt.subplots(figsize=(7.5, 0.26 * len(kept) + 1.2))
    ax.barh(kept.label, kept["count"], color=SERIES[0], height=0.72)
    ax.grid(axis="y", visible=False)
    for y, (n, s) in enumerate(zip(kept["count"], kept.share_of_kept)):
        ax.text(n, y, f"  {n:,}  ({s:.1%})", va="center", fontsize=8, color=INK_2)
    ax.set_xlim(0, kept["count"].max() * 1.28)
    ax.set_xlabel("events (train + valid)")
    ax.set_title(f"Event class distribution: {metrics['n_classes']} visual classes, "
                 f"largest/smallest = {metrics['imbalance_ratio']:.0f}x")
    fig.savefig(out)
    plt.close(fig)


def _heatmap(matrix: pd.DataFrame, out: pathlib.Path, title: str, cbar_label: str,
             diverging: bool, fmt: str = "{:.2f}") -> None:
    style()
    fig, ax = plt.subplots(figsize=(0.62 * matrix.shape[1] + 3.2, 0.3 * matrix.shape[0] + 1.6))
    vals = matrix.values.astype(float)
    if diverging:  # ratios: symmetric on a log scale around 1
        logv = np.log2(np.clip(vals, 1e-3, None))
        lim = max(1.0, np.nanpercentile(np.abs(logv), 98))
        im = ax.imshow(logv, cmap=DIVERGING, norm=diverging_norm(-lim, 0, lim), aspect="auto")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
        ticks = np.arange(-np.floor(lim), np.floor(lim) + 1)
        cb.set_ticks(ticks)
        cb.set_ticklabels([f"{2 ** t:g}x" for t in ticks])
    else:
        im = ax.imshow(vals, cmap=SEQUENTIAL, aspect="auto")
        cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label(cbar_label, color=INK_2)
    cb.outline.set_visible(False)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns, rotation=40, ha="right")
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    if matrix.size <= 260:
        for (i, j), v in np.ndenumerate(vals):
            if np.isfinite(v):
                dark = (abs(np.log2(max(v, 1e-3))) > 0.9 * lim) if diverging else (v > np.nanmax(vals) * 0.6)
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if dark else "#191919")
    ax.set_title(title)
    fig.savefig(out)
    plt.close(fig)


def share_ratio_heatmap(table: pd.DataFrame, by: str, out: pathlib.Path, label_order: list[str]) -> None:
    m = table.pivot_table(index="label", columns=by, values="share_ratio").reindex(label_order)
    _heatmap(m, out, f"Label share by {by}, relative to the overall share (1x = same as overall)",
             "share in group / overall share", diverging=True)


def per_match_heatmap(table: pd.DataFrame, by: str, out: pathlib.Path, label_order: list[str]) -> None:
    m = table.pivot_table(index="label", columns=by, values="per_match").reindex(label_order)
    _heatmap(m, out, f"Events per match by {by}", "events per match", diverging=False)


def confusion_heatmap(m: pd.DataFrame, out: pathlib.Path, title: str, min_label: float = 0.10) -> None:
    """Row-normalised confusion matrix; cells of at least `min_label` carry their percentage."""
    style()
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    vals = m.values.astype(float)
    im = ax.imshow(vals, cmap=SEQUENTIAL, vmin=0, vmax=max(0.5, np.nanmax(vals)), aspect="equal")
    cb = fig.colorbar(im, ax=ax, shrink=0.75)
    cb.set_label("share of the true class's events", color=INK_2)
    cb.outline.set_visible(False)
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=50, ha="right", fontsize=8)
    ax.set_yticks(range(m.shape[0]), m.index, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true label (most common at the top)")
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for (i, j), v in np.ndenumerate(vals):
        if np.isfinite(v) and v >= min_label:
            ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=6.5,
                    color="#ffffff" if v > 0.3 else "#191919")
    ax.set_title(title)
    fig.savefig(out)
    plt.close(fig)


def top_confusions_chart(top: pd.DataFrame, models: list[str], names: dict, out: pathlib.Path,
                         n: int = 12) -> None:
    """Dot plot: the pairs with the highest mean rate over models, one dot per model."""
    style()
    wide = top.pivot_table(index=["label", "pred"], columns="model", values="rate")
    wide = wide.reindex(columns=models).fillna(0.0)  # a missing cell is a pair that model never made
    order = wide.mean(axis=1).sort_values(ascending=False).head(n).index[::-1]
    wide = wide.loc[order]
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(wide) + 1.4))
    y = np.arange(len(wide))
    ax.hlines(y, wide.min(axis=1), wide.max(axis=1), color="#c2c2c2", linewidth=1.5, zorder=1)
    offsets = np.linspace(0.14, -0.14, len(models))  # small vertical offsets so equal rates stay visible
    for i, m in enumerate(models):
        ax.scatter(wide[m], y + offsets[i], s=40, color=SERIES[i], edgecolor="white", linewidth=1.5, zorder=3,
                   label=names.get(m, m))
    ax.set_yticks(y, [f"{a} → {b}" for a, b in wide.index])
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_xlabel("share of the true class's test events predicted as the other class")
    ax.set_title("Most confused event pairs (true → predicted), pooled over 5 folds x 2 seeds")
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(out)
    plt.close(fig)


def recall_vs_share(classes: pd.DataFrame, model: str, title: str, out: pathlib.Path) -> None:
    """Recall of each class against its share of test events (log scale), labelled points."""
    style()
    d = classes[(classes.model == model) & (classes.support_events > 0)]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.scatter(d.true_share, d.recall, s=40, color=SERIES[0], edgecolor="white", linewidth=1.5, zorder=3)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1%}" if v < 0.01 else f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylim(-0.03, 1.0)
    ax.set_xlim(d.true_share.min() / 1.5, d.true_share.max() * 2.2)
    ax.set_xlabel("share of test events (log scale)")
    ax.set_ylabel("recall")
    ax.set_title(title)
    _place_labels(fig, ax, d.true_share.values, d.recall.values, d.label.tolist())
    fig.savefig(out)
    plt.close(fig)


def _place_labels(fig, ax, xs, ys, labels, fontsize=7):
    """Label each point at the first nearby position that overlaps no earlier label or point."""
    candidates = [((5, 2), "left", "bottom"), ((5, -3), "left", "top"), ((-5, 2), "right", "bottom"),
                  ((-5, -3), "right", "top"), ((0, 7), "center", "bottom"), ((0, -7), "center", "top"),
                  ((5, 11), "left", "bottom"), ((5, -12), "left", "top"), ((-5, 11), "right", "bottom"),
                  ((-5, -12), "right", "top")]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    pts = ax.transData.transform(np.column_stack([xs, ys]))
    placed = []
    for i in np.argsort(-np.asarray(ys)):
        for k, (off, ha, va) in enumerate(candidates):
            t = ax.annotate(labels[i], (xs[i], ys[i]), xytext=off, textcoords="offset points",
                            ha=ha, va=va, fontsize=fontsize, color=INK_2)
            bb = t.get_window_extent(renderer).expanded(1.04, 1.1)
            hits_point = any(bb.contains(px, py) for j, (px, py) in enumerate(pts) if j != i)
            if k == len(candidates) - 1 or not (hits_point or any(bb.overlaps(p) for p in placed)):
                placed.append(bb)
                break
            t.remove()


def phase_chart(phase: pd.DataFrame, out: pathlib.Path, top: list[str]) -> None:
    """Events per match in each 15-minute window: total, then the most common labels."""
    style()
    total = phase.groupby("window", observed=True)["per_match"].sum().reindex(WINDOWS)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.6]})
    a1.bar(WINDOWS, total.values, color=SERIES[0], width=0.7)
    a1.grid(axis="x", visible=False)
    for x, v in enumerate(total.values):
        a1.text(x, v, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color=INK_2)
    a1.set_title("All visual events per match, by window")
    a1.set_ylabel("events per match")
    a1.tick_params(axis="x", rotation=30)
    for i, lab in enumerate(top):
        s = phase[phase.label == lab].set_index("window")["per_match"].reindex(WINDOWS)
        a2.plot(WINDOWS, s.values, marker="o", markersize=4, color=SERIES[i], label=lab)
    a2.set_title(f"Top {len(top)} labels per match, by window (45+ and 90+ are stoppage time)")
    a2.legend(loc="upper left", fontsize=7.5, ncol=2)
    a2.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
