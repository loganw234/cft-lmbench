#!/usr/bin/env python3
"""Regenerate all cft-lmbench README & paper figures directly from results/*/summary.json.

Usage:
    python scripts/generate_figures.py
    python scripts/generate_figures.py --results-dir results --out-dir docs/figures

Automatically discovers every `summary.json` under `results/` so adding new models
regenerates the full visual suite with zero manual edits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Clean publication palette (colorblind-safe Okabe-Ito inspired)
MODEL_STYLES = [
    {"color": "#1b4965", "marker": "o", "ls": "-"},   # deep navy
    {"color": "#c84b31", "marker": "s", "ls": "-"},   # terracotta red
    {"color": "#2d6a4f", "marker": "^", "ls": "-"},   # forest green
    {"color": "#7b2cbf", "marker": "D", "ls": "-"},   # plum
    {"color": "#d97706", "marker": "v", "ls": "-"},   # amber
    {"color": "#0077b6", "marker": "P", "ls": "-"},   # steel blue
    {"color": "#6b7280", "marker": "X", "ls": "-"},   # slate
]

TIERS = ("A", "B", "C", "D")
TIER_LABELS = [
    "Tier A\n(canonical)",
    "Tier B\n(opaque-names)",
    "Tier C\n(opaque-tokens)",
    "Tier D\n(permuted)",
]
DIFFS = ("L1", "L2", "L3", "L4")


def _setup_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#fbfbfa",
        "axes.edgecolor": "#cbd5e1",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#e2e8f0",
        "grid.linewidth": 0.7,
        "grid.linestyle": "-",
        "axes.axisbelow": True,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#cbd5e1",
        "legend.fontsize": 9,
        "savefig.dpi": 200,
    })


def load_summaries(results_dir: Path) -> list[dict]:
    summaries: list[dict] = []
    if not results_dir.is_dir():
        return summaries
    for p in sorted(results_dir.glob("*/summary.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        data["_run_dir"] = p.parent.name
        summaries.append(data)
    # Sort by Tier A pass rate descending so legends read cleanly top-to-bottom.
    summaries.sort(
        key=lambda d: d.get("tiers", {}).get("A", {}).get("overall", {}).get("pass_rate", 0.0),
        reverse=True,
    )
    return summaries


def plot_tier_profiles(summaries: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    x = np.arange(len(TIERS))

    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        label = s["model"]
        tiers = s.get("tiers", {})
        ys, lo_err, hi_err = [], [], []
        cftl_y, cfta_y = [], []
        for t in TIERS:
            ov = tiers.get(t, {}).get("overall", {})
            p = 100.0 * ov.get("pass_rate", np.nan)
            lo = 100.0 * ov.get("ci95_lo", np.nan)
            hi = 100.0 * ov.get("ci95_hi", np.nan)
            ys.append(p)
            lo_err.append(max(0.0, p - lo))
            hi_err.append(max(0.0, hi - p))
            bl = tiers.get(t, {}).get("by_language", {})
            cftl_y.append(100.0 * bl.get("cftl", {}).get("pass_rate", np.nan))
            cfta_y.append(100.0 * bl.get("cfta", {}).get("pass_rate", np.nan))

        ax1.errorbar(
            x, ys, yerr=[lo_err, hi_err],
            color=st["color"], marker=st["marker"], lw=2.2, ms=6.5, capsize=3.5, capthick=1.1,
            label=f"{label}  (A:{ys[0]:.1f}% → D:{ys[3]:.1f}%)",
        )

        ax2.plot(x, cftl_y, color=st["color"], marker=st["marker"], lw=2.0, ms=5.5, ls="-")
        ax2.plot(x, cfta_y, color=st["color"], marker=st["marker"], lw=2.0, ms=5.5, ls="--", alpha=0.85)

    ax1.set_title("Overall Pass@1 Across Semantic-Shift Tiers (95% Wilson CI)")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(TIER_LABELS)
    ax1.set_ylim(-2, 108)

    ax2.set_title("Declarative (.cftl, solid) vs. Assembly (.cfta, dashed)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(TIER_LABELS)

    # Clean bottom legends outside plot axes so lower-tier curves are never obscured.
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2 if len(summaries) >= 4 else 1,
        fontsize=8.3,
        columnspacing=1.1,
    )
    from matplotlib.lines import Line2D
    style_handles = [
        Line2D([0], [0], color="#334155", lw=2.2, ls="-", label=".cftl (declarative)"),
        Line2D([0], [0], color="#334155", lw=2.2, ls="--", label=".cfta (assembly)"),
    ]
    model_handles = [
        Line2D(
            [0], [0],
            color=MODEL_STYLES[i % len(MODEL_STYLES)]["color"],
            marker=MODEL_STYLES[i % len(MODEL_STYLES)]["marker"],
            lw=2.0, ms=5.5, label=s["model"],
        )
        for i, s in enumerate(summaries)
    ]
    ax2.legend(
        handles=style_handles + model_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=3 if len(summaries) >= 4 else 2,
        fontsize=8.3,
        columnspacing=1.1,
    )

    n_tasks = summaries[0]["tiers"]["A"]["overall"]["n"] if summaries else 0
    fig.suptitle(f"cft-lmbench v1 — Four-Tier Semantic-Shift Profiles (N = {n_tasks} paired tasks/tier)",
                 fontsize=13, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.28, wspace=0.08)
    fig.savefig(out_path)
    plt.close(fig)


def plot_difficulty_heatmaps(summaries: list[dict], out_path: Path) -> None:
    n_models = len(summaries)
    if n_models <= 3:
        nrows, ncols = 1, n_models
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.9 * ncols + 1.0, 4.4), squeeze=False)
    else:
        ncols = 3
        nrows = (n_models + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(14.4, 4.15 * nrows + 0.6), squeeze=False)

    im = None
    flat_axes = axes.ravel()
    used_axes = []
    for idx, s in enumerate(summaries):
        ax = flat_axes[idx]
        used_axes.append(ax)
        mat = np.full((len(DIFFS), len(TIERS)), np.nan)
        counts = [["" for _ in TIERS] for _ in DIFFS]
        tiers = s.get("tiers", {})
        for r, d in enumerate(DIFFS):
            for c, t in enumerate(TIERS):
                dinfo = tiers.get(t, {}).get("by_difficulty", {}).get(d)
                if dinfo and dinfo.get("n", 0) > 0:
                    mat[r, c] = 100.0 * dinfo["pass_rate"]
                    counts[r][c] = f"{mat[r, c]:.1f}%\n({dinfo['passed']}/{dinfo['n']})"

        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(np.arange(len(TIERS)))
        ax.set_xticklabels([f"Tier {t}" for t in TIERS])
        ax.set_yticks(np.arange(len(DIFFS)))
        ax.set_yticklabels(DIFFS)
        ax.set_title(s["model"])
        ax.grid(False)
        if idx % ncols == 0:
            ax.set_ylabel("Difficulty Stratum")
        for r in range(len(DIFFS)):
            for c in range(len(TIERS)):
                val = mat[r, c]
                if np.isfinite(val):
                    txt_color = "#ffffff" if val >= 62.0 else "#111827"
                    ax.text(c, r, counts[r][c], ha="center", va="center",
                            fontsize=9.2, fontweight="bold", color=txt_color)

    for idx in range(n_models, len(flat_axes)):
        flat_axes[idx].axis("off")

    fig.suptitle("Difficulty (L1–L4) × Semantic-Shift Tier Pass Rate",
                 fontsize=13.5, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.06, right=0.90, top=0.89 if nrows > 1 else 0.84,
                        bottom=0.08 if nrows > 1 else 0.12, wspace=0.18, hspace=0.30)
    if im is not None:
        cax = fig.add_axes([0.92, 0.12, 0.018, 0.74])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("Pass@1 (%)")

    fig.savefig(out_path)
    plt.close(fig)


def plot_tier_d_trap_and_tokens(summaries: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.7))

    # Left: Tier D outcome decomposition (Pass / Pure Prior Leakage / Truncated Thinking / Other Failure)
    models = [s["model"] for s in summaries]
    y_pos = np.arange(len(models))
    pass_pct, prior_pct, trunc_pct, other_pct = [], [], [], []
    for s in summaries:
        ov = s.get("tiers", {}).get("D", {}).get("overall", {})
        n = max(1, ov.get("n", 1))
        p = 100.0 * ov.get("passed", 0) / n
        pl = 100.0 * ov.get("prior_leakage_count", 0) / n
        tr = 100.0 * ov.get("truncated_count", 0) / n
        ot = max(0.0, 100.0 - p - pl - tr)
        pass_pct.append(p)
        prior_pct.append(pl)
        trunc_pct.append(tr)
        other_pct.append(ot)

    pass_a = np.array(pass_pct)
    prior_a = np.array(prior_pct)
    trunc_a = np.array(trunc_pct)
    other_a = np.array(other_pct)

    bar_h = 0.56
    ax1.barh(y_pos, pass_a, height=bar_h, color="#2d6a4f", label="Passed Tier D (obeyed permuted spec)")
    ax1.barh(y_pos, prior_a, left=pass_a, height=bar_h, color="#c84b31",
             label="Pure prior leakage (valid Tier-A code)")
    ax1.barh(y_pos, trunc_a, left=pass_a + prior_a, height=bar_h, color="#d97706",
             label="Truncated thinking (budget exhaustion)")
    ax1.barh(y_pos, other_a, left=pass_a + prior_a + trunc_a, height=bar_h, color="#94a3b8",
             label="Other failure (partial swap / syntax / math)")

    for i, (p, pl, tr, ot) in enumerate(zip(pass_a, prior_a, trunc_a, other_a)):
        if p >= 9:
            ax1.text(p / 2, i, f"{p:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=8.6)
        if pl >= 7:
            ax1.text(p + pl / 2, i, f"{pl:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=8.6)
        if tr >= 7:
            ax1.text(p + pl + tr / 2, i, f"{tr:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=8.6)
        if ot >= 7:
            ax1.text(p + pl + tr + ot / 2, i, f"{ot:.1f}%", ha="center", va="center", color="#111827", fontweight="bold", fontsize=8.6)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Tier D Tasks (%)")
    ax1.set_title("Tier D (Permuted) Outcome & Failure Mode")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.3)

    # Right: Mean completion & reasoning tokens across Tiers A..D
    x = np.arange(len(TIERS))
    width = 0.78 / max(1, len(summaries))
    max_tok = 1.0
    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        tiers = s.get("tiers", {})
        ctoks = [tiers.get(t, {}).get("overall", {}).get("mean_completion_tokens") or 0.0 for t in TIERS]
        rtoks = [tiers.get(t, {}).get("overall", {}).get("mean_reasoning_tokens") for t in TIERS]
        max_tok = max(max_tok, max(ctoks) if ctoks else 1.0)
        offset = (idx - (len(summaries) - 1) / 2.0) * width
        bars = ax2.bar(x + offset, ctoks, width=width * 0.90, color=st["color"], alpha=0.88, label=s["model"])
        # Overlay reasoning portion if present
        if any(r is not None for r in rtoks):
            rvals = [r or 0.0 for r in rtoks]
            ax2.bar(x + offset, rvals, width=width * 0.90, color="none", edgecolor="#ffffff", hatch="///", linewidth=0.5)
        for b, val in zip(bars, ctoks):
            if val > 0:
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    val + max_tok * 0.018,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.8,
                    color=st["color"],
                    fontweight="bold",
                )

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Tier {t}" for t in TIERS])
    ax2.set_ylabel("Mean Completion Tokens / Task")
    ax2.set_title("Test-Time Token Cost Across Tiers (Hatched = Reasoning)")
    ax2.set_ylim(0, max_tok * 1.24)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2 if len(summaries) >= 4 else 1,
        fontsize=8.4,
    )

    fig.suptitle("The False-Prior Trap: Accuracy Decomposition & Thinking-Compute Tax",
                 fontsize=13, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.29, wspace=0.22)
    fig.savefig(out_path)
    plt.close(fig)


def plot_family_breakdown(summaries: list[dict], out_path: Path) -> None:
    # Collect ordered families (cftl first, then cfta)
    fam_set = set()
    for s in summaries:
        fam_set.update(s.get("tiers", {}).get("A", {}).get("by_family", {}).keys())
    families = sorted(fam_set, key=lambda f: (0 if f.startswith("cftl") else 1, f))

    fig, ax = plt.subplots(figsize=(11.2, 6.2))
    y = np.arange(len(families))
    offsets = np.linspace(-0.28, 0.28, len(summaries)) if len(summaries) > 1 else [0.0]

    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        t_a = s.get("tiers", {}).get("A", {}).get("by_family", {})
        t_d = s.get("tiers", {}).get("D", {}).get("by_family", {})
        a_vals = [100.0 * t_a.get(f, {}).get("pass_rate", np.nan) for f in families]
        d_vals = [100.0 * t_d.get(f, {}).get("pass_rate", np.nan) for f in families]
        yi = y + offsets[idx]

        for j in range(len(families)):
            if np.isfinite(a_vals[j]) and np.isfinite(d_vals[j]):
                ax.plot([d_vals[j], a_vals[j]], [yi[j], yi[j]], color=st["color"], lw=2.0, alpha=0.58)
        ax.scatter(a_vals, yi, color=st["color"], marker="o", s=54, zorder=4)
        ax.scatter(d_vals, yi, color="#ffffff", edgecolor=st["color"], marker="D", s=50, lw=1.8, zorder=5)

    # Separator between .cftl and .cfta families
    n_cftl = sum(1 for f in families if f.startswith("cftl"))
    if 0 < n_cftl < len(families):
        ax.axhline(n_cftl - 0.5, color="#64748b", ls=":", lw=1.1)

    ax.set_yticks(y)
    ax.set_yticklabels(families)
    ax.invert_yaxis()
    ax.set_xlim(-2, 105)
    ax.set_xlabel("Pass@1 (%)")
    ax.set_title("Per-Family Semantic-Shift Drop: Tier A (filled circle) → Tier D (open diamond)")

    from matplotlib.lines import Line2D
    marker_handles = [
        Line2D([0], [0], color="#334155", marker="o", ls="none", ms=7, label="Tier A (canonical)"),
        Line2D([0], [0], color="#334155", marker="D", mfc="#ffffff", mew=1.8, ls="none", ms=7, label="Tier D (permuted)"),
    ]
    model_handles = [
        Line2D([0], [0], color=MODEL_STYLES[i % len(MODEL_STYLES)]["color"], lw=3.0, label=s["model"])
        for i, s in enumerate(summaries)
    ]
    ax.legend(
        handles=marker_handles + model_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
        fontsize=8.6,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.22, right=0.97, top=0.92, bottom=0.19)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate cft-lmbench figures from results/*/summary.json")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="docs/figures")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    res_dir = (root / args.results_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summaries = load_summaries(res_dir)
    if not summaries:
        print(f"ERROR: no summary.json files found under {res_dir}", file=sys.stderr)
        return 1

    _setup_style()
    plot_tier_profiles(summaries, out_dir / "tier_profiles.png")
    plot_difficulty_heatmaps(summaries, out_dir / "difficulty_heatmap.png")
    plot_tier_d_trap_and_tokens(summaries, out_dir / "tier_d_prior_trap.png")
    plot_family_breakdown(summaries, out_dir / "family_breakdown.png")

    print(f"Generated 4 figures in {out_dir} from {len(summaries)} model(s): {[s['model'] for s in summaries]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
