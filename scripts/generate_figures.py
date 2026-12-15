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
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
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
            color=st["color"], marker=st["marker"], lw=2.2, ms=7, capsize=4, capthick=1.2,
            label=label,
        )
        # Annotate exact percentages neatly clear of errorbar caps
        for xi, yi, lo_e, hi_e in zip(x, ys, lo_err, hi_err):
            if np.isfinite(yi):
                if idx % 2 == 0:
                    y_anchor = yi + hi_e
                    dy = 6.5
                else:
                    y_anchor = yi - lo_e
                    dy = -10.5
                ax1.annotate(
                    f"{yi:.1f}%", (xi, y_anchor), xytext=(0, dy),
                    textcoords="offset points", ha="center", va="center",
                    fontsize=8.3, color=st["color"], fontweight="bold",
                )

        ax2.plot(x, cftl_y, color=st["color"], marker=st["marker"], lw=2.0, ms=6, ls="-",
                 label=f"{label} (.cftl)")
        ax2.plot(x, cfta_y, color=st["color"], marker=st["marker"], lw=2.0, ms=6, ls="--",
                 alpha=0.85, label=f"{label} (.cfta)")

    ax1.set_title("Overall Pass@1 Across Semantic-Shift Tiers (95% Wilson CI)")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(TIER_LABELS)
    ax1.set_ylim(0, 112)
    ax1.legend(loc="lower left")

    ax2.set_title("Declarative (.cftl, solid) vs. Assembly (.cfta, dashed)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(TIER_LABELS)
    ax2.legend(loc="lower left", fontsize=8.4)

    n_tasks = summaries[0]["tiers"]["A"]["overall"]["n"] if summaries else 0
    fig.suptitle(f"cft-lmbench v1 — Four-Tier Semantic-Shift Profiles (N = {n_tasks} paired tasks/tier)",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path)
    plt.close(fig)


def plot_difficulty_heatmaps(summaries: list[dict], out_path: Path) -> None:
    n_models = len(summaries)
    fig, axes = plt.subplots(1, n_models, figsize=(5.4 * n_models + 0.8, 4.4), squeeze=False)

    im = None
    for idx, s in enumerate(summaries):
        ax = axes[0, idx]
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
        for r in range(len(DIFFS)):
            for c in range(len(TIERS)):
                val = mat[r, c]
                if np.isfinite(val):
                    txt_color = "#ffffff" if val >= 62.0 else "#111827"
                    ax.text(c, r, counts[r][c], ha="center", va="center",
                            fontsize=9, fontweight="bold", color=txt_color)

    axes[0, 0].set_ylabel("Difficulty Stratum")
    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.03)
        cbar.set_label("Pass@1 (%)")

    fig.suptitle("Difficulty (L1–L4) × Semantic-Shift Tier Pass Rate",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.08, right=0.88, top=0.84, bottom=0.12, wspace=0.18)
    fig.savefig(out_path)
    plt.close(fig)


def plot_tier_d_trap_and_tokens(summaries: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.2))

    # Left: Tier D outcome decomposition (Pass / Pure Prior Leakage / Other Failure)
    models = [s["model"] for s in summaries]
    y_pos = np.arange(len(models))
    pass_pct, prior_pct, other_pct = [], [], []
    for s in summaries:
        ov = s.get("tiers", {}).get("D", {}).get("overall", {})
        n = max(1, ov.get("n", 1))
        p = 100.0 * ov.get("passed", 0) / n
        pl = 100.0 * ov.get("prior_leakage_count", 0) / n
        ot = max(0.0, 100.0 - p - pl)
        pass_pct.append(p)
        prior_pct.append(pl)
        other_pct.append(ot)

    pass_a = np.array(pass_pct)
    prior_a = np.array(prior_pct)
    other_a = np.array(other_pct)

    bar_h = 0.52
    ax1.barh(y_pos, pass_a, height=bar_h, color="#2d6a4f", label="Passed Tier D (obeyed permuted spec)")
    ax1.barh(y_pos, prior_a, left=pass_a, height=bar_h, color="#c84b31",
             label="Pure prior leakage (valid Tier-A code)")
    ax1.barh(y_pos, other_a, left=pass_a + prior_a, height=bar_h, color="#94a3b8",
             label="Other failure (partial swap / syntax / math)")

    for i, (p, pl, ot) in enumerate(zip(pass_a, prior_a, other_a)):
        if p >= 10:
            ax1.text(p / 2, i, f"{p:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=9)
        if pl >= 8:
            ax1.text(p + pl / 2, i, f"{pl:.1f}%", ha="center", va="center", color="#ffffff", fontweight="bold", fontsize=9)
        if ot >= 8:
            ax1.text(p + pl + ot / 2, i, f"{ot:.1f}%", ha="center", va="center", color="#111827", fontweight="bold", fontsize=9)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(models)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Tier D Tasks (%)")
    ax1.set_title("Tier D (Permuted) Outcome & False-Prior Leakage")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=1, fontsize=8.4)

    # Right: Mean completion & reasoning tokens across Tiers A..D
    x = np.arange(len(TIERS))
    width = 0.72 / max(1, len(summaries))
    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        tiers = s.get("tiers", {})
        ctoks = [tiers.get(t, {}).get("overall", {}).get("mean_completion_tokens") or 0.0 for t in TIERS]
        rtoks = [tiers.get(t, {}).get("overall", {}).get("mean_reasoning_tokens") for t in TIERS]
        offset = (idx - (len(summaries) - 1) / 2.0) * width
        bars = ax2.bar(x + offset, ctoks, width=width * 0.92, color=st["color"], alpha=0.88, label=s["model"])
        # Overlay reasoning portion if present
        if any(r is not None for r in rtoks):
            rvals = [r or 0.0 for r in rtoks]
            ax2.bar(x + offset, rvals, width=width * 0.92, color="none", edgecolor="#ffffff", hatch="///", linewidth=0.5)
        for b, val in zip(bars, ctoks):
            if val > 0:
                ax2.text(b.get_x() + b.get_width() / 2, val + 22, f"{val:.0f}",
                         ha="center", va="bottom", fontsize=8, color=st["color"], fontweight="bold")

    ax2.set_xticks(x)
    ax2.set_xticklabels([f"Tier {t}" for t in TIERS])
    ax2.set_ylabel("Mean Completion Tokens / Task")
    ax2.set_title("Test-Time Token Cost Across Tiers (Hatched = Reasoning)")
    ax2.set_ylim(0, max(1.0, ax2.get_ylim()[1] * 1.15))
    ax2.legend(loc="upper left")

    fig.suptitle("The False-Prior Trap: Accuracy Decomposition & Thinking-Compute Tax",
                 fontsize=13, fontweight="bold", y=0.97)
    fig.subplots_adjust(left=0.14, right=0.97, top=0.84, bottom=0.28, wspace=0.24)
    fig.savefig(out_path)
    plt.close(fig)


def plot_family_breakdown(summaries: list[dict], out_path: Path) -> None:
    # Collect ordered families (cftl first, then cfta)
    fam_set = set()
    for s in summaries:
        fam_set.update(s.get("tiers", {}).get("A", {}).get("by_family", {}).keys())
    families = sorted(fam_set, key=lambda f: (0 if f.startswith("cftl") else 1, f))

    fig, ax = plt.subplots(figsize=(10.8, 5.4))
    y = np.arange(len(families))
    offsets = np.linspace(-0.22, 0.22, len(summaries)) if len(summaries) > 1 else [0.0]

    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        t_a = s.get("tiers", {}).get("A", {}).get("by_family", {})
        t_d = s.get("tiers", {}).get("D", {}).get("by_family", {})
        a_vals = [100.0 * t_a.get(f, {}).get("pass_rate", np.nan) for f in families]
        d_vals = [100.0 * t_d.get(f, {}).get("pass_rate", np.nan) for f in families]
        yi = y + offsets[idx]

        for j in range(len(families)):
            if np.isfinite(a_vals[j]) and np.isfinite(d_vals[j]):
                ax.plot([d_vals[j], a_vals[j]], [yi[j], yi[j]], color=st["color"], lw=2.0, alpha=0.55)
        ax.scatter(a_vals, yi, color=st["color"], marker="o", s=58, zorder=4, label=f"{s['model']} — Tier A")
        ax.scatter(d_vals, yi, color="#ffffff", edgecolor=st["color"], marker="D", s=56, lw=1.8, zorder=5,
                   label=f"{s['model']} — Tier D")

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
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=min(4, max(2, len(summaries))), fontsize=8.6)
    fig.subplots_adjust(left=0.22, right=0.97, top=0.91, bottom=0.22)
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
