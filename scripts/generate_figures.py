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
        # Skip single-tier control directories (e.g. v1_2_aplus_*, v1_3_aplus_*) that do not span A..D.
        if not set(TIERS).issubset(set(data.get("tiers", {}).keys())):
            continue
        data["_run_dir"] = p.parent.name
        summaries.append(data)
    # Sort by Tier A pass rate descending so legends read cleanly top-to-bottom.
    summaries.sort(
        key=lambda d: d.get("tiers", {}).get("A", {}).get("overall", {}).get("pass_rate", 0.0),
        reverse=True,
    )
    return summaries


def _suite_tag(summaries: list[dict]) -> str:
    versions = sorted({str(s.get("meta", {}).get("suite_version") or "lmbench-v1.0") for s in summaries})
    if len(versions) == 1:
        v = versions[0]
        return f"{v} archived" if v in ("lmbench-v1", "lmbench-v1.0") else v
    return "/".join(versions)


def _active_tiers(summaries: list[dict]) -> list[str]:
    present = {t for s in summaries for t in s.get("tiers", {}).keys()}
    order = ("A", "A+", "B", "C", "D")
    active = [t for t in order if t in present]
    return active or list(TIERS)


def _tier_label(t: str) -> str:
    return {
        "A": "Tier A\n(canonical)",
        "A+": "Tier A+\n(canon+table)",
        "B": "Tier B\n(opaque-names)",
        "C": "Tier C\n(opaque-tokens)",
        "D": "Tier D\n(permuted)",
    }.get(t, f"Tier {t}")


def plot_tier_profiles(summaries: list[dict], out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.6), sharey=True)
    active_tiers = _active_tiers(summaries)
    x = np.arange(len(active_tiers))

    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        label = s["model"]
        tiers = s.get("tiers", {})
        ys, lo_err, hi_err = [], [], []
        cftl_y, cfta_y = [], []
        for t in active_tiers:
            ov = tiers.get(t, {}).get("overall", {})
            p = 100.0 * ov.get("pass_rate", np.nan)
            lo = 100.0 * ov.get("ci95_lo", np.nan)
            hi = 100.0 * ov.get("ci95_hi", np.nan)
            ys.append(p)
            lo_err.append(max(0.0, p - lo) if np.isfinite(p) and np.isfinite(lo) else 0.0)
            hi_err.append(max(0.0, hi - p) if np.isfinite(p) and np.isfinite(hi) else 0.0)
            bl = tiers.get(t, {}).get("by_language", {})
            cftl_y.append(100.0 * bl.get("cftl", {}).get("pass_rate", np.nan))
            cfta_y.append(100.0 * bl.get("cfta", {}).get("pass_rate", np.nan))

        first_t, last_t = active_tiers[0], active_tiers[-1]
        a_str = f"{ys[0]:.1f}%" if np.isfinite(ys[0]) else "n/a"
        d_str = f"{ys[-1]:.1f}%" if np.isfinite(ys[-1]) else "n/a"
        ax1.errorbar(
            x, ys, yerr=[lo_err, hi_err],
            color=st["color"], marker=st["marker"], lw=2.2, ms=6.5, capsize=3.5, capthick=1.1,
            label=f"{label}  ({first_t}:{a_str} → {last_t}:{d_str})",
        )

        ax2.plot(x, cftl_y, color=st["color"], marker=st["marker"], lw=2.0, ms=5.5, ls="-")
        ax2.plot(x, cfta_y, color=st["color"], marker=st["marker"], lw=2.0, ms=5.5, ls="--", alpha=0.85)

    ax1.set_title("Overall Pass@1 Across Semantic-Shift Tiers (95% Wilson CI)")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_tier_label(t) for t in active_tiers])
    ax1.set_ylim(-2, 108)

    ax2.set_title("Declarative (.cftl, solid) vs. Assembly (.cfta, dashed)")
    ax2.set_xticks(x)
    ax2.set_xticklabels([_tier_label(t) for t in active_tiers])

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

    n_tasks = 0
    for s in summaries:
        for t in active_tiers:
            n_val = s.get("tiers", {}).get(t, {}).get("overall", {}).get("n", 0)
            if n_val:
                n_tasks = max(n_tasks, int(n_val))
    fig.suptitle(
        f"cft-lmbench ({_suite_tag(summaries)}) — Semantic-Shift Profiles (N = {n_tasks} paired tasks/tier)",
        fontsize=13, fontweight="bold", y=0.97,
    )
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.28, wspace=0.08)
    fig.savefig(out_path)
    plt.close(fig)


def plot_difficulty_heatmaps(summaries: list[dict], out_path: Path) -> None:
    active_tiers = _active_tiers(summaries)
    n_models = len(summaries)
    if n_models <= 3:
        nrows, ncols = 1, max(1, n_models)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.9 * ncols + 1.0, 4.4), squeeze=False)
    else:
        ncols = 3
        nrows = (n_models + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(14.4, 4.15 * nrows + 0.6), squeeze=False)

    im = None
    flat_axes = axes.ravel()
    for idx, s in enumerate(summaries):
        ax = flat_axes[idx]
        mat = np.full((len(DIFFS), len(active_tiers)), np.nan)
        counts = [["" for _ in active_tiers] for _ in DIFFS]
        tiers = s.get("tiers", {})
        for r, d in enumerate(DIFFS):
            for c, t in enumerate(active_tiers):
                dinfo = tiers.get(t, {}).get("by_difficulty", {}).get(d)
                if dinfo and dinfo.get("n", 0) > 0:
                    mat[r, c] = 100.0 * dinfo["pass_rate"]
                    counts[r][c] = f"{mat[r, c]:.1f}%\n({dinfo['passed']}/{dinfo['n']})"

        im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
        ax.set_xticks(np.arange(len(active_tiers)))
        ax.set_xticklabels([f"Tier {t}" for t in active_tiers])
        ax.set_yticks(np.arange(len(DIFFS)))
        ax.set_yticklabels(DIFFS)
        ax.set_title(s["model"])
        ax.grid(False)
        if idx % ncols == 0:
            ax.set_ylabel("Difficulty Stratum")
        for r in range(len(DIFFS)):
            for c in range(len(active_tiers)):
                val = mat[r, c]
                if np.isfinite(val):
                    txt_color = "#ffffff" if val >= 62.0 else "#111827"
                    ax.text(c, r, counts[r][c], ha="center", va="center",
                            fontsize=9.2, fontweight="bold", color=txt_color)

    for idx in range(n_models, len(flat_axes)):
        flat_axes[idx].axis("off")

    fig.suptitle(
        f"Difficulty (L1–L4) × Semantic-Shift Tier Pass Rate ({_suite_tag(summaries)})",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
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
    active_tiers = _active_tiers(summaries)

    # Left: Tier D outcome decomposition (only models with Tier D evaluated)
    td_summaries = [s for s in summaries if s.get("tiers", {}).get("D", {}).get("overall", {}).get("n", 0) > 0]
    models = [s["model"] for s in td_summaries]
    y_pos = np.arange(len(models))
    pass_pct, prior_pct, trunc_pct, other_pct = [], [], [], []
    for s in td_summaries:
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

    if len(td_summaries) > 0:
        pass_a = np.array(pass_pct)
        prior_a = np.array(prior_pct)
        trunc_a = np.array(trunc_pct)
        other_a = np.array(other_pct)

        bar_h = 0.56
        ax1.barh(y_pos, pass_a, height=bar_h, color="#2d6a4f", label="Passed Tier D (obeyed permuted spec)")
        ax1.barh(y_pos, prior_a, left=pass_a, height=bar_h, color="#c84b31",
                 label="Pure prior leakage (valid Tier-A code)")
        ax1.barh(y_pos, trunc_a, left=pass_a + prior_a, height=bar_h, color="#d97706",
                 label="Truncated (thinking + output budget exhaustion)")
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
        ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, fontsize=8.3)
    else:
        ax1.text(0.5, 0.5, "No Tier D results", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_xlim(0, 100)
    ax1.set_xlabel("Share of Tier D Tasks (%)")
    ax1.set_title("Tier D (Permuted) Outcome & Failure Mode")

    # Right: Mean completion tokens across active tiers (API-reported reasoning tokens hatched)
    x = np.arange(len(active_tiers))
    width = 0.78 / max(1, len(summaries))
    max_tok = 1.0
    for idx, s in enumerate(summaries):
        st = MODEL_STYLES[idx % len(MODEL_STYLES)]
        tiers = s.get("tiers", {})
        ctoks = [tiers.get(t, {}).get("overall", {}).get("mean_completion_tokens") or 0.0 for t in active_tiers]
        rtoks = [tiers.get(t, {}).get("overall", {}).get("mean_reasoning_tokens") for t in active_tiers]
        max_tok = max(max_tok, max(ctoks) if ctoks else 1.0)
        offset = (idx - (len(summaries) - 1) / 2.0) * width
        bars = ax2.bar(x + offset, ctoks, width=width * 0.90, color=st["color"], alpha=0.88, label=s["model"])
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
    ax2.set_xticklabels([f"Tier {t}" for t in active_tiers])
    ax2.set_ylabel("Mean Completion Tokens / Task")
    ax2.set_title("Test-Time Token Cost (Hatched = API-Reported Reasoning)")
    ax2.set_ylim(0, max_tok * 1.24)
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2 if len(summaries) >= 4 else 1,
        fontsize=8.4,
    )

    fig.suptitle(
        f"The False-Prior Trap: Accuracy Decomposition & Thinking-Compute Tax ({_suite_tag(summaries)})",
        fontsize=13, fontweight="bold", y=0.97,
    )
    fig.subplots_adjust(left=0.14, right=0.97, top=0.86, bottom=0.29, wspace=0.22)
    fig.savefig(out_path)
    plt.close(fig)


def plot_family_breakdown(summaries: list[dict], out_path: Path) -> None:
    fam_set = set()
    for s in summaries:
        for t in ("A", "D", "B", "C", "A+"):
            fam_set.update(s.get("tiers", {}).get(t, {}).get("by_family", {}).keys())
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

    n_cftl = sum(1 for f in families if f.startswith("cftl"))
    if 0 < n_cftl < len(families):
        ax.axhline(n_cftl - 0.5, color="#64748b", ls=":", lw=1.1)

    ax.set_yticks(y)
    ax.set_yticklabels(families)
    ax.invert_yaxis()
    ax.set_xlim(-2, 105)
    ax.set_xlabel("Pass@1 (%)")
    ax.set_title(f"Per-Family Semantic-Shift Drop ({_suite_tag(summaries)}): Tier A (circle) → Tier D (diamond)")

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


def plot_mechanistic_friction_and_slips(
    mech_data: dict,
    friction_data: dict,
    out_path: Path,
) -> None:
    """3-panel mechanistic figure: Tier-D decomposition, single-op slip pairs, and Tier B/C self-catch."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(17.6, 5.6), gridspec_kw={"width_ratios": [1.18, 0.94, 1.16]}
    )

    models_m = mech_data.get("models", {})
    models_f = friction_data.get("models", {})
    scoring_ver = str(mech_data.get("scoring_version") or "lmbench-v1.2")
    total_rows = int(mech_data.get("total_rows_analyzed") or 0)

    # Dynamic canonical model ordering (zero hardcoded model aliases, A3-09 / A4-01)
    td_order = sorted(
        [
            m
            for m, mdata in models_m.items()
            if mdata.get("tier_d_prior_decomposition", {}).get("n", 0) > 0
            and "D" in mdata.get("failure_buckets_by_tier", {})
        ],
        key=lambda m: models_m[m]["tier_d_prior_decomposition"].get("passed", 0)
        / max(1, models_m[m]["tier_d_prior_decomposition"].get("n", 1)),
        reverse=True,
    )

    y1 = np.arange(len(td_order))
    seg_defs = [
        ("Passed", "#2d6a4f"),
        ("Pure Prior Leak", "#c84b31"),
        ("Single-Op Slip", "#f59e0b"),
        ("Truncated Think", "#7c3aed"),
        ("Truncated Out", "#c084fc"),
        ("Other Failure", "#94a3b8"),
    ]
    stacks: dict[str, list[float]] = {k: [] for k, _ in seg_defs}
    td_ns: list[int] = []
    for m in td_order:
        b = models_m[m]["failure_buckets_by_tier"]["D"]
        n_int = int(sum(b.values()) or 1)
        td_ns.append(n_int)
        n = float(n_int)
        passed = b.get("passed", 0)
        pure = b.get("pure_prior_leakage", 0)
        slip = b.get("partial_prior_slip", 0)
        trunc_t = b.get("truncated_thinking", 0)
        trunc_o = b.get("truncated_output", 0)
        other = max(0, n_int - passed - pure - slip - trunc_t - trunc_o)
        stacks["Passed"].append(100.0 * passed / n)
        stacks["Pure Prior Leak"].append(100.0 * pure / n)
        stacks["Single-Op Slip"].append(100.0 * slip / n)
        stacks["Truncated Think"].append(100.0 * trunc_t / n)
        stacks["Truncated Out"].append(100.0 * trunc_o / n)
        stacks["Other Failure"].append(100.0 * other / n)

    if len(td_order) > 0:
        left = np.zeros(len(td_order))
        for label, color in seg_defs:
            vals = np.array(stacks[label])
            ax1.barh(y1, vals, left=left, height=0.58, color=color, edgecolor="#ffffff", lw=0.7, label=label)
            left += vals

        for idx, m in enumerate(td_order):
            td = models_m[m]["tier_d_prior_decomposition"]
            comb = int(td.get("combined_prior_attributed", 0))
            prior_width = stacks["Pure Prior Leak"][idx] + stacks["Single-Op Slip"][idx]
            if comb >= 15 and prior_width >= 10.0:
                pct = 100.0 * td.get("combined_share_of_failures", 0.0)
                ax1.text(
                    stacks["Passed"][idx] + prior_width / 2.0,
                    idx,
                    f"{comb}\n({pct:.0f}% fail)",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="#ffffff",
                    fontweight="bold",
                )
            elif stacks["Truncated Think"][idx] >= 12.0:
                trunc = int(models_m[m]["failure_buckets_by_tier"]["D"].get("truncated_thinking", 0))
                pct_t = 100.0 * trunc / max(1, int(td.get("failed", 1)))
                ax1.text(
                    stacks["Passed"][idx] + prior_width + stacks["Truncated Think"][idx] / 2.0,
                    idx,
                    f"{trunc}\n({pct_t:.0f}% fail)",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    color="#ffffff",
                    fontweight="bold",
                )

        ax1.set_yticks(y1)
        ax1.set_yticklabels(td_order, fontsize=8.8)
        ax1.invert_yaxis()
        ax1.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
            fontsize=7.6,
            columnspacing=0.8,
            handlelength=1.1,
        )
    else:
        ax1.text(0.5, 0.5, "No Tier D diagnostics", ha="center", va="center", transform=ax1.transAxes)

    n_label = f"N = {td_ns[0]}" if td_ns and len(set(td_ns)) == 1 else (f"N = {min(td_ns)}–{max(td_ns)}" if td_ns else "N = 0")
    ax1.set_xlim(0, 100)
    ax1.set_xlabel(f"Share of Tier-D Tasks (%, {n_label})")
    ax1.set_title(f"A. Tier-D Prior Trap Decomposition ({scoring_ver})")

    # --- Panel B: Top Single-Operator Partial Prior Slips (exact sum via Other bar, A3-09 / A4-17) ---
    agg_pairs = mech_data.get("aggregate_tier_d_partial_slip_by_pair", {})
    sorted_pairs = list(agg_pairs.items())
    total_slips = sum(int(v) for _, v in sorted_pairs)
    if len(sorted_pairs) > 9:
        top_pairs = sorted_pairs[:9]
        other_pairs = sorted_pairs[9:]
        other_sum = sum(int(v) for _, v in other_pairs)
        plot_pairs = top_pairs + [(f"Other ({len(other_pairs)} pairs)", other_sum)]
        bar_colors = ["#d97706"] * len(top_pairs) + ["#94a3b8"]
    else:
        plot_pairs = sorted_pairs
        bar_colors = ["#d97706"] * len(plot_pairs)

    y2 = np.arange(len(plot_pairs))
    p_labels = [k.replace(" <-> ", " ↔ ").replace("<->", " ↔ ") for k, _ in plot_pairs]
    p_vals = [int(v) for _, v in plot_pairs]

    if plot_pairs:
        bars2 = ax2.barh(y2, p_vals, height=0.62, color=bar_colors, edgecolor="#475569", lw=0.6)
        for bar, val in zip(bars2, p_vals):
            ax2.text(
                val + max(p_vals) * 0.025,
                bar.get_y() + bar.get_height() / 2.0,
                str(val),
                va="center",
                ha="left",
                fontsize=8.4,
                fontweight="bold",
                color="#1e293b",
            )
        ax2.set_yticks(y2)
        ax2.set_yticklabels(p_labels, fontsize=8.4)
        ax2.invert_yaxis()
        ax2.set_xlim(0, max(p_vals) * 1.24)
    else:
        ax2.text(0.5, 0.5, "No single-op slips", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_xlabel("Single-Op Slip Count (All Models)")
    ax2.set_title(f"B. Single-Op Prior Slips (n = {total_slips})")

    # --- Panel C: In-Trace Strict Technical Canonical Self-Catch (Tiers B & C, emitted-code only) ---
    sc_order = []
    for m, fdata in models_f.items():
        tb_rate = fdata.get("tiers", {}).get("B", {}).get("behavioral", {}).get("canonical_self_catch_rate")
        tc_rate = fdata.get("tiers", {}).get("C", {}).get("behavioral", {}).get("canonical_self_catch_rate")
        if tb_rate is not None or tc_rate is not None:
            sc_order.append(m)
    sc_order.sort(
        key=lambda m: (
            models_f[m].get("tiers", {}).get("B", {}).get("behavioral", {}).get("canonical_self_catch_rate") or -1.0,
            models_f[m].get("tiers", {}).get("C", {}).get("behavioral", {}).get("canonical_self_catch_rate") or -1.0,
        ),
        reverse=True,
    )

    y3 = np.arange(len(sc_order))
    h3 = 0.34
    if sc_order:
        sc_b = [
            100.0 * r if (r := models_f[m].get("tiers", {}).get("B", {}).get("behavioral", {}).get("canonical_self_catch_rate")) is not None else np.nan
            for m in sc_order
        ]
        sc_c = [
            100.0 * r if (r := models_f[m].get("tiers", {}).get("C", {}).get("behavioral", {}).get("canonical_self_catch_rate")) is not None else np.nan
            for m in sc_order
        ]
        b_vals = [v if np.isfinite(v) else 0.0 for v in sc_b]
        c_vals = [v if np.isfinite(v) else 0.0 for v in sc_c]

        b_bars = ax3.barh(y3 - h3 / 2, b_vals, height=h3, color="#1b4965", label="Tier B (opaque-names)")
        c_bars = ax3.barh(y3 + h3 / 2, c_vals, height=h3, color="#0077b6", alpha=0.82, label="Tier C (opaque-tokens)")

        for bar, val in zip(b_bars, sc_b):
            if np.isfinite(val):
                ax3.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=8.0, color="#1b4965", fontweight="bold")
        for bar, val in zip(c_bars, sc_c):
            if np.isfinite(val):
                ax3.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=8.0, color="#005f8c", fontweight="bold")

        if "qwen3-1.7b-cft-grpo" in sc_order:
            g_idx = sc_order.index("qwen3-1.7b-cft-grpo")
            ax3.axhspan(g_idx - 0.45, g_idx + 0.45, color="#fef2f2", zorder=0)

        ax3.set_yticks(y3)
        ax3.set_yticklabels(sc_order, fontsize=8.8)
        ax3.invert_yaxis()
        ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.2)
    else:
        ax3.text(0.5, 0.5, "No Tier B/C traces", ha="center", va="center", transform=ax3.transAxes)
    ax3.set_xlim(0, 118)
    ax3.set_xlabel("Clean Emitted Code After Tech Mention in <think> (%)")
    ax3.set_title("C. In-Trace Canonical Self-Catch (Tiers B & C)")

    fig.suptitle(
        f"Mechanistic Prior-Interference Diagnostics Across {total_rows:,} Hardened {scoring_ver} Completions",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.23, wspace=0.62)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate cft-lmbench figures from results/*/summary.json")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="docs/figures")
    ap.add_argument("--mechanistic-json", default="docs/mechanistic_diagnostics.json")
    ap.add_argument("--friction-json", default="docs/reasoning_friction.json")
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

    n_figs = 4
    mech_p = (root / args.mechanistic_json).resolve()
    fric_p = (root / args.friction_json).resolve()
    if mech_p.is_file() and fric_p.is_file():
        plot_mechanistic_friction_and_slips(
            json.loads(mech_p.read_text(encoding="utf-8")),
            json.loads(fric_p.read_text(encoding="utf-8")),
            out_dir / "mechanistic_friction_and_slips.png",
        )
        n_figs = 5

    print(f"Generated {n_figs} figures in {out_dir} from {len(summaries)} model(s): {[s['model'] for s in summaries]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
