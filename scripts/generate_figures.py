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


def load_summaries(results_dir: Path, *, include_prefix: str | None = None, exclude_prefix: str | None = None) -> list[dict]:
    summaries: list[dict] = []
    if not results_dir.is_dir():
        return summaries
    for p in sorted(results_dir.glob("*/summary.json")):
        dname = p.parent.name
        if include_prefix and not dname.startswith(include_prefix):
            continue
        if exclude_prefix and dname.startswith(exclude_prefix):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        # Skip single-tier control directories (e.g. v1_2_aplus_*, v1_3_aplus_*) that do not span A..D.
        if not set(TIERS).issubset(set(data.get("tiers", {}).keys())):
            continue
        data["_run_dir"] = dname
        summaries.append(data)
    # Sort by Tier A pass rate descending so legends read cleanly top-to-bottom.
    summaries.sort(
        key=lambda d: d.get("tiers", {}).get("A", {}).get("overall", {}).get("pass_rate", 0.0),
        reverse=True,
    )
    return summaries


def load_phase_a_all(results_dir: Path) -> dict[str, dict]:
    """Load all lmbench-v1.3 Phase A arm summaries keyed by canonical `model` label (including A9)."""
    out: dict[str, dict] = {}
    if not results_dir.is_dir():
        return out
    for p in sorted(results_dir.glob("v1_3_*/summary.json")):
        dname = p.parent.name
        if dname.startswith("v1_3_aplus_"):
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        data["_run_dir"] = dname
        out[str(data["model"])] = data
    return out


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
    sc_count = sum(
        1
        for fdata in models_f.values()
        if fdata.get("tiers", {}).get("B", {}).get("behavioral", {}).get("canonical_self_catch_rate") is not None
        or fdata.get("tiers", {}).get("C", {}).get("behavioral", {}).get("canonical_self_catch_rate") is not None
    )
    max_rows = max(len(td_order), sc_count, 6)
    fig_h = max(5.6, 0.37 * max_rows + 2.3) if max_rows > 8 else 5.6
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(18.4 if max_rows > 8 else 17.6, fig_h), gridspec_kw={"width_ratios": [1.22, 0.92, 1.18]}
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
            if comb >= 15 and prior_width >= (14.0 if max_rows > 8 else 10.0):
                pct = 100.0 * td.get("combined_share_of_failures", 0.0)
                lbl_txt = f"{comb} ({pct:.0f}%)" if max_rows > 8 else f"{comb}\n({pct:.0f}% fail)"
                ax1.text(
                    stacks["Passed"][idx] + prior_width / 2.0,
                    idx,
                    lbl_txt,
                    ha="center",
                    va="center",
                    fontsize=6.9 if max_rows > 8 else 7.5,
                    color="#ffffff",
                    fontweight="bold",
                )
            elif stacks["Truncated Think"][idx] >= (16.0 if max_rows > 8 else 12.0):
                trunc = int(models_m[m]["failure_buckets_by_tier"]["D"].get("truncated_thinking", 0))
                pct_t = 100.0 * trunc / max(1, int(td.get("failed", 1)))
                lbl_txt = f"{trunc} ({pct_t:.0f}%)" if max_rows > 8 else f"{trunc}\n({pct_t:.0f}% fail)"
                ax1.text(
                    stacks["Passed"][idx] + prior_width + stacks["Truncated Think"][idx] / 2.0,
                    idx,
                    lbl_txt,
                    ha="center",
                    va="center",
                    fontsize=6.8 if max_rows > 8 else 7.3,
                    color="#ffffff",
                    fontweight="bold",
                )

        ax1.set_yticks(y1)
        ax1.set_yticklabels(td_order, fontsize=8.4 if max_rows > 8 else 8.8)
        ax1.invert_yaxis()
        ax1.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.075 if max_rows > 8 else -0.17),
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
                ax3.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=7.2 if max_rows > 8 else 8.0, color="#1b4965", fontweight="bold")
        for bar, val in zip(c_bars, sc_c):
            if np.isfinite(val):
                ax3.text(val + 1.2, bar.get_y() + bar.get_height() / 2.0, f"{val:.1f}%", va="center", fontsize=7.2 if max_rows > 8 else 8.0, color="#005f8c", fontweight="bold")

        if "qwen3-1.7b-cft-grpo" in sc_order:
            g_idx = sc_order.index("qwen3-1.7b-cft-grpo")
            ax3.axhspan(g_idx - 0.45, g_idx + 0.45, color="#fef2f2", zorder=0)

        ax3.set_yticks(y3)
        ax3.set_yticklabels(sc_order, fontsize=8.4 if max_rows > 8 else 8.8)
        ax3.invert_yaxis()
        ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.075 if max_rows > 8 else -0.17), ncol=2, fontsize=8.2)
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
    if max_rows > 8:
        fig.subplots_adjust(left=0.125, right=0.985, top=0.92, bottom=0.12, wspace=0.58)
    else:
        fig.subplots_adjust(left=0.11, right=0.985, top=0.86, bottom=0.23, wspace=0.62)
    fig.savefig(out_path)
    plt.close(fig)


def _tier_pct(s: dict, tier: str, lang: str | None = None) -> tuple[float, float, float]:
    tinfo = s.get("tiers", {}).get(tier, {})
    blk = tinfo.get("by_language", {}).get(lang, {}) if lang else tinfo.get("overall", {})
    if not blk or not blk.get("n"):
        return np.nan, 0.0, 0.0
    p = 100.0 * float(blk["pass_rate"])
    lo = 100.0 * float(blk.get("ci95_lo", blk["pass_rate"]))
    hi = 100.0 * float(blk.get("ci95_hi", blk["pass_rate"]))
    return p, max(0.0, p - lo), max(0.0, hi - p)


def plot_phase_a_specialization_rigidity(
    arms: dict[str, dict],
    fric_data: dict | None,
    out_path: Path,
) -> None:
    """3-panel H3 + H5 figure: Qwen3-4B & 1.7B specialization curves + A+ vs D frontier."""
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(17.6, 5.9), gridspec_kw={"width_ratios": [1.18, 1.05, 1.05]}
    )
    tiers = ("A", "A+", "B", "C", "D")
    x = np.arange(len(tiers))

    styles_4b = [
        ("qwen3-4b-base",        "4B Base (unspecialized)", "#1b4965", "o", "-",  2.7),
        ("qwen3-4b-cft-sft",     "4B + SFT",                "#c84b31", "s", "-",  2.0),
        ("qwen3-4b-cft-grpo",    "4B + GRPO v1",            "#d97706", "^", "--", 2.0),
        ("qwen3-4b-cft-grpo-v2", "4B + SFT→GRPO v2",        "#2d6a4f", "D", "-",  2.2),
        ("qwen3-4b-cft-star",    "4B + STaR",               "#7b2cbf", "v", "-.", 2.0),
    ]
    for key, label, col, mk, ls, lw in styles_4b:
        if key not in arms:
            continue
        ys, lo, hi = zip(*[_tier_pct(arms[key], t) for t in tiers])
        ax1.errorbar(
            x, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=lw, ms=6.2,
            capsize=3.0, capthick=1.0, label=label, zorder=4 if key.endswith("base") else 3,
        )
    # Overlay A9 (bijection seed=101) invariance control directly on B & C
    if "qwen3-4b-seed101" in arms:
        s101 = arms["qwen3-4b-seed101"]
        xb = [tiers.index("B"), tiers.index("C")]
        yb = [_tier_pct(s101, "B")[0], _tier_pct(s101, "C")[0]]
        ax1.scatter(
            xb, yb, marker="*", s=180, color="#0ea5e9", edgecolor="#0f172a", lw=1.0,
            zorder=6, label="4B Base (seed=101 control: C Δ=0.0 pp)",
        )
    ax1.annotate(
        "Canonical lift\n(+13 to +16.4 pp)",
        xy=(1, 74.4), xytext=(1.35, 86.0),
        arrowprops={"arrowstyle": "->", "color": "#7b2cbf", "lw": 1.3},
        fontsize=8.3, fontweight="bold", color="#581c87",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#faf5ff", "ec": "#c084fc", "lw": 0.8},
    )
    ax1.annotate(
        "Rigidity crash\n(−25 to −32 pp;\n4.4×–5.6× leaks)",
        xy=(4, 24.4), xytext=(2.25, 8.0),
        arrowprops={"arrowstyle": "->", "color": "#c84b31", "lw": 1.3},
        fontsize=8.3, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fef2f2", "ec": "#f87171", "lw": 0.8},
    )
    ax1.set_title("A. Qwen3-4B: Canonical Gain vs. Shift Rigidity")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([_tier_label(t) for t in tiers], fontsize=8.4)
    ax1.set_ylim(-2, 102)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0)

    styles_17b = [
        ("qwen3-1.7b-base",        "1.7B Base",          "#1b4965", "o", "-",  2.5),
        ("qwen3-1.7b-cft-sft",     "1.7B + SFT",         "#c84b31", "s", "-",  2.0),
        ("qwen3-1.7b-cft-grpo",    "1.7B + GRPO v1",     "#d97706", "^", "--", 2.0),
        ("qwen3-1.7b-cft-grpo-v2", "1.7B + SFT→GRPO v2", "#2d6a4f", "D", "-",  2.1),
        ("qwen3-1.7b-cft-star",    "1.7B + STaR",        "#7b2cbf", "v", "-.", 2.0),
    ]
    for key, label, col, mk, ls, lw in styles_17b:
        if key not in arms:
            continue
        ys, lo, hi = zip(*[_tier_pct(arms[key], t) for t in tiers])
        ax2.errorbar(
            x, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=lw, ms=5.8,
            capsize=2.8, capthick=0.9, label=label,
        )
    ax2.annotate(
        "C collapses to 4–6%\n(D leaks 29 → 60–72)",
        xy=(3, 4.5), xytext=(1.55, 29.0),
        arrowprops={"arrowstyle": "->", "color": "#b45309", "lw": 1.2},
        fontsize=8.2, fontweight="bold", color="#92400e",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fffbeb", "ec": "#fbbf24", "lw": 0.8},
    )
    ax2.set_title("B. Qwen3-1.7B: Specialization Below Threshold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([_tier_label(t) for t in tiers], fontsize=8.4)
    ax2.set_ylim(-2, 102)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, fontsize=8.0)

    # Panel C: Pareto Trade-Off (Tier A+ vs Tier D) for 4B + 1.7B + Reference Base Models
    pareto_specs = [
        ("qwen3-14b-base",        "Qwen3-14B",      "#0f766e", "P", 110, (-12, -16), False),
        ("qwen3-8b-base",         "Qwen3-8B",       "#0284c7", "P", 105, (9, -3),    False),
        ("qwen3-4b-base",         "4B Base",        "#1b4965", "o", 120, (-62, 10),  False),
        ("qwen3-4b-cft-grpo-v2",  "4B GRPO v2",     "#2d6a4f", "D", 105, (10, 10),   False),
        ("qwen3-4b-cft-sft",      "4B SFT",         "#c84b31", "s", 100, (-66, 12),  True),
        ("qwen3-4b-cft-grpo",     "4B GRPO v1",     "#d97706", "^", 105, (-78, -22), True),
        ("qwen3-4b-cft-star",     "4B STaR",        "#7b2cbf", "v", 105, (10, -16),  False),
        ("qwen3-1.7b-base",       "1.7B Base",      "#64748b", "o", 75,  (7, 4),     False),
        ("qwen3-1.7b-cft-grpo-v2","1.7B GRPO v2",   "#94a3b8", "D", 75,  (7, 4),     False),
    ]
    ax3.plot([0, 100], [0, 100], ls=":", color="#94a3b8", lw=1.2, label="Zero rigidity (D = A+)")
    base4 = arms.get("qwen3-4b-base")
    if base4:
        bx, by = _tier_pct(base4, "A+")[0], _tier_pct(base4, "D")[0]
        for k in ("qwen3-4b-cft-sft", "qwen3-4b-cft-grpo", "qwen3-4b-cft-grpo-v2", "qwen3-4b-cft-star"):
            if k in arms:
                tx, ty = _tier_pct(arms[k], "A+")[0], _tier_pct(arms[k], "D")[0]
                ax3.annotate(
                    "", xy=(tx, ty), xytext=(bx, by),
                    arrowprops={"arrowstyle": "->", "color": "#cbd5e1", "lw": 1.3, "shrinkA": 7, "shrinkB": 7},
                )
    for key, lbl, col, mk, sz, offs, leader in pareto_specs:
        if key not in arms:
            continue
        px, py = _tier_pct(arms[key], "A+")[0], _tier_pct(arms[key], "D")[0]
        d_leaks = arms[key].get("tiers", {}).get("D", {}).get("overall", {}).get("prior_leakage_count", 0)
        ax3.scatter([px], [py], color=col, marker=mk, s=sz, edgecolor="#ffffff", lw=0.9, zorder=5)
        tag = f"{lbl}\n({d_leaks} leaks)" if key.startswith("qwen3-4b") else lbl
        ap = {"arrowstyle": "-", "color": col, "lw": 0.9, "alpha": 0.75} if leader else None
        ax3.annotate(
            tag, xy=(px, py), xytext=offs, textcoords="offset points",
            fontsize=7.6, fontweight="bold" if "4B" in lbl else "normal", color=col,
            arrowprops=ap,
        )
    ax3.set_title("C. Specialization–Rigidity Frontier (A+ vs. D)")
    ax3.set_xlabel("Canonical Tier A+ Pass@1 (%)")
    ax3.set_ylabel("Permuted Tier D Pass@1 (%)")
    ax3.set_xlim(10, 98)
    ax3.set_ylim(-4, 96)
    ax3.legend(loc="upper left", fontsize=8.0)

    fig.suptitle(
        "The Specialization–Rigidity Law (H3) & Bijection-Seed Control (H5) — Phase A Native BF16 (N = 250/tier)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(left=0.05, right=0.985, top=0.86, bottom=0.26, wspace=0.18)
    fig.savefig(out_path)
    plt.close(fig)


def plot_phase_a_scaling_and_compute_pairs(arms: dict[str, dict], out_path: Path) -> None:
    """2-panel H4 + Causal Test-Time Compute figure across 5 matched family pairs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.8, 6.0), gridspec_kw={"width_ratios": [1.02, 1.18]})

    # Panel A: Qwen3 0.6B -> 14B scaling ladder
    ladder = [
        (0.6,  "qwen3-0.6b-base"),
        (1.7,  "qwen3-1.7b-base"),
        (4.0,  "qwen3-4b-base"),
        (8.0,  "qwen3-8b-base"),
        (14.0, "qwen3-14b-base"),
    ]
    present = [(sz, k) for sz, k in ladder if k in arms]
    xs = [sz for sz, _ in present]
    tier_styles = [
        ("A",  "Tier A (canonical)",     "#1b4965", "o", "-"),
        ("A+", "Tier A+ (canon+table)",  "#0077b6", "s", "--"),
        ("B",  "Tier B (opaque-names)",  "#2d6a4f", "^", "-"),
        ("C",  "Tier C (opaque-tokens)", "#d97706", "D", "-"),
        ("D",  "Tier D (permuted)",      "#c84b31", "v", "-"),
    ]
    for t, lbl, col, mk, ls in tier_styles:
        ys, lo, hi = zip(*[_tier_pct(arms[k], t) for _, k in present])
        ax1.errorbar(
            xs, ys, yerr=[lo, hi], color=col, marker=mk, ls=ls, lw=2.2, ms=6.5,
            capsize=3.0, label=lbl,
        )
    ax1.axvspan(1.7, 4.0, color="#fef3c7", alpha=0.45, zorder=0)
    ax1.text(
        2.6, 86.0, "Sharp 1.7B → 4B\nphase transition\n(C: +51.6 pp,\n D: +50.8 pp)",
        ha="center", va="center", fontsize=8.3, fontweight="bold", color="#92400e",
        bbox={"boxstyle": "round,pad=0.28", "fc": "#fffbeb", "ec": "#f59e0b", "lw": 0.9},
    )
    ax1.set_xscale("log")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{s:g}B" for s in xs])
    ax1.minorticks_off()
    ax1.set_xlabel("Model Parameter Scale (Log Scale, Qwen3 Native BF16)")
    ax1.set_ylabel("Pass@1 (%)")
    ax1.set_ylim(-3, 103)
    ax1.set_title("A. Qwen3 Scaling Ladder (0.6B → 14B, H4)")
    ax1.legend(loc="lower right", fontsize=8.3)

    # Panel B: Causal Test-Time Compute Pairs (Think ON minus Think OFF / Instruct)
    pairs = [
        ("Granite-3.3\n(2B)",        "granite-3.3-2b-nothink", "granite-3.3-2b-think"),
        ("Phi-4-mini\n(3.8B)",       "phi4-mini-instruct",     "phi4-mini-reasoning"),
        ("OLMo-3\n(7B)",             "olmo3-7b-instruct",      "olmo3-7b-think"),
        ("Qwen3\n(8B, same ckpt)",   "qwen3-8b-nothink",       "qwen3-8b-base"),
        ("Phi-4\n(14.7B)",           "phi4-14b",               "phi4-reasoning-plus"),
    ]
    valid_pairs = [(lbl, off_k, on_k) for lbl, off_k, on_k in pairs if off_k in arms and on_k in arms]
    xp = np.arange(len(valid_pairs))
    bw = 0.25
    d_tiers = [("A", "Δ Tier A (canonical)", "#1b4965"), ("C", "Δ Tier C (opaque-tokens)", "#d97706"), ("D", "Δ Tier D (permuted)", "#c84b31")]
    ax2.axhline(0.0, color="#334155", lw=1.1)
    for ti, (t, lbl, col) in enumerate(d_tiers):
        deltas = [_tier_pct(arms[on_k], t)[0] - _tier_pct(arms[off_k], t)[0] for _, off_k, on_k in valid_pairs]
        offs = (ti - 1) * bw
        bars = ax2.bar(xp + offs, deltas, width=bw * 0.92, color=col, alpha=0.9, label=lbl, edgecolor="#ffffff", lw=0.6)
        for b, val in zip(bars, deltas):
            va = "bottom" if val >= 0 else "top"
            pad = 1.2 if val >= 0 else -1.4
            ax2.text(
                b.get_x() + b.get_width() / 2.0, val + pad, f"{val:+.1f}",
                ha="center", va=va, fontsize=7.6, fontweight="bold", color=col,
            )
    # Annotate Tier-D pure prior leakage collapse above each large pair (distinguish overthinking truncation!)
    for pi, (lbl, off_k, on_k) in enumerate(valid_pairs):
        dov_off = arms[off_k]["tiers"]["D"]["overall"]
        dov_on = arms[on_k]["tiers"]["D"]["overall"]
        l_off = dov_off.get("prior_leakage_count", 0)
        l_on = dov_on.get("prior_leakage_count", 0)
        tt_on = dov_on.get("truncated_thinking_count", 0)
        n_on = max(1, dov_on.get("n", 250))
        d_delta = _tier_pct(arms[on_k], "D")[0] - _tier_pct(arms[off_k], "D")[0]
        if l_off >= 20:
            top_y = max(
                _tier_pct(arms[on_k], t)[0] - _tier_pct(arms[off_k], t)[0]
                for t in ("A", "C", "D")
            )
            if d_delta < 0 and tt_on / n_on >= 0.35:
                txt = f"Overthinking!\n{100.0 * tt_on / n_on:.0f}% trunc\n(leaks {l_off}→{l_on})"
                tcol, fc, ec = "#92400e", "#fffbeb", "#f59e0b"
            else:
                txt = f"D leaks:\n{l_off} → {l_on}"
                tcol, fc, ec = "#166534", "#f0fdf4", "#4ade80"
            ax2.text(
                pi, max(top_y + 7.5, 14.0),
                txt,
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=tcol,
                bbox={"boxstyle": "round,pad=0.22", "fc": fc, "ec": ec, "lw": 0.8},
            )
    ax2.set_xticks(xp)
    ax2.set_xticklabels([p[0] for p in valid_pairs], fontsize=8.8)
    ax2.set_ylabel("Pass@1 Gain from Test-Time Thinking (pp)")
    ax2.set_ylim(-20, 74)
    ax2.set_title("B. Matched Thinking Gains Across 4 Families (Scale × Compute)")
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.suptitle(
        "Scale Phase Transitions & Cross-Family Test-Time Compute Causal Pairs (Phase A Native BF16)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.14, wspace=0.16)
    fig.savefig(out_path)
    plt.close(fig)


def plot_phase_a_cross_family_leaderboard(
    arms: dict[str, dict],
    mech_data: dict | None,
    out_path: Path,
) -> None:
    """Full 27-arm sorted heatmap (A, A+, B, C, D) paired with Tier-D outcome decomposition."""
    full_arms = [
        s for s in arms.values()
        if set(("A", "A+", "B", "C", "D")).issubset(set(s.get("tiers", {}).keys()))
    ]
    tiers = ("A", "A+", "B", "C", "D")
    full_arms.sort(
        key=lambda s: float(np.mean([_tier_pct(s, t)[0] for t in tiers])),
        reverse=True,
    )
    n_arms = len(full_arms)
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(16.6, max(8.5, 0.41 * n_arms + 1.8)),
        gridspec_kw={"width_ratios": [1.05, 1.25]},
        sharey=True,
    )

    mat = np.zeros((n_arms, len(tiers)))
    labels = []
    for i, s in enumerate(full_arms):
        labels.append(s["model"])
        for j, t in enumerate(tiers):
            mat[i, j] = _tier_pct(s, t)[0]

    im = ax1.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax1.set_xticks(np.arange(len(tiers)))
    ax1.set_xticklabels([f"Tier {t}" for t in tiers], fontsize=9.5, fontweight="bold")
    ax1.set_yticks(np.arange(n_arms))
    ax1.set_yticklabels(labels, fontsize=8.9)
    ax1.grid(False)
    for i in range(n_arms):
        for j in range(len(tiers)):
            val = mat[i, j]
            col = "#ffffff" if val >= 58.0 else "#0f172a"
            ax1.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color=col)
    ax1.set_title("A. 5-Tier Pass@1 Matrix (Sorted by 5-Tier Mean)")

    # Right panel: Tier-D 6-bucket decomposition
    seg_defs = [
        ("Passed",          "#2d6a4f"),
        ("Pure Prior Leak", "#c84b31"),
        ("Single-Op Slip",  "#f59e0b"),
        ("Truncated Think", "#7c3aed"),
        ("Truncated Out",   "#c084fc"),
        ("Other Failure",   "#94a3b8"),
    ]
    mech_models = (mech_data or {}).get("models", {})
    stacks = {k: np.zeros(n_arms) for k, _ in seg_defs}
    for i, s in enumerate(full_arms):
        m = s["model"]
        if m in mech_models and "D" in mech_models[m].get("failure_buckets_by_tier", {}):
            b = mech_models[m]["failure_buckets_by_tier"]["D"]
            n_tot = float(sum(b.values()) or 1)
            passed = b.get("passed", 0)
            pure = b.get("pure_prior_leakage", 0)
            slip = b.get("partial_prior_slip", 0)
            tt = b.get("truncated_thinking", 0)
            to = b.get("truncated_output", 0)
            oth = max(0, int(n_tot) - passed - pure - slip - tt - to)
        else:
            ov = s["tiers"]["D"]["overall"]
            n_tot = float(ov.get("n") or 1)
            passed = ov.get("passed", 0)
            pure = ov.get("prior_leakage_count", 0)
            slip = ov.get("prior_slip_count", 0)
            tt = ov.get("truncated_thinking_count", 0)
            to = ov.get("truncated_output_count", 0)
            oth = max(0, int(n_tot) - passed - pure - slip - tt - to)
        stacks["Passed"][i] = 100.0 * passed / n_tot
        stacks["Pure Prior Leak"][i] = 100.0 * pure / n_tot
        stacks["Single-Op Slip"][i] = 100.0 * slip / n_tot
        stacks["Truncated Think"][i] = 100.0 * tt / n_tot
        stacks["Truncated Out"][i] = 100.0 * to / n_tot
        stacks["Other Failure"][i] = 100.0 * oth / n_tot

    y = np.arange(n_arms)
    left = np.zeros(n_arms)
    for lbl, col in seg_defs:
        vals = stacks[lbl]
        ax2.barh(y, vals, left=left, height=0.72, color=col, edgecolor="#ffffff", lw=0.5, label=lbl)
        for i, v in enumerate(vals):
            if v >= 9.0 and lbl in ("Passed", "Pure Prior Leak", "Truncated Think"):
                ax2.text(
                    left[i] + v / 2.0, i, f"{v:.0f}%",
                    ha="center", va="center", fontsize=7.5, fontweight="bold", color="#ffffff",
                )
        left += vals
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("Share of Tier-D Tasks (%, N = 250)")
    ax2.set_title("B. Tier-D (Permuted) Outcome & Failure-Mode Decomposition")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=3, fontsize=8.4)
    ax2.grid(axis="y", visible=False)

    fig.suptitle(
        f"cft-lmbench Phase A Complete Cross-Family Leaderboard ({n_arms} Full-Suite Arms, Native BF16, lmbench-v1.3)",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    fig.subplots_adjust(left=0.16, right=0.985, top=0.935, bottom=0.095, wspace=0.06)
    fig.savefig(out_path)
    plt.close(fig)


def plot_phase_a_opaque_cfta_and_languages(arms: dict[str, dict], out_path: Path) -> None:
    """2-panel surprise figure: 3-family Opaque-.cfta Boost + Declarative-vs-Assembly language split."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.6, 6.0), gridspec_kw={"width_ratios": [1.08, 1.12]})
    tiers = ("A", "B", "C", "D")
    x = np.arange(len(tiers))

    cfta_models = [
        ("qwen3-14b-base",      "Qwen3-14B",           "#0f766e", "o", "-",  2.3),
        ("phi4-reasoning-plus", "Phi-4-reasoning-plus","#7b2cbf", "D", "-",  2.3),
        ("qwen3-8b-base",       "Qwen3-8B (boost!)",   "#c84b31", "s", "-",  2.6),
        ("qwen3-4b-base",       "Qwen3-4B (boost!)",   "#d97706", "^", "-",  2.4),
        ("olmo3-7b-think",      "OLMo-3-7B-Think (boost!)", "#0077b6", "P", "-", 2.3),
        ("phi4-14b",            "Phi-4 14B (no-think)","#64748b", "s", "--", 1.8),
        ("r1-distill-llama-8b", "r1-distill-llama-8b (boost!)", "#2d6a4f", "v", "-", 2.2),
        ("qwen3-8b-nothink",    "Qwen3-8B (no-think)", "#94a3b8", "o", ":",  1.8),
    ]
    for key, lbl, col, mk, ls, lw in cfta_models:
        if key not in arms:
            continue
        ys = [_tier_pct(arms[key], t, lang="cfta")[0] for t in tiers]
        ax1.plot(x, ys, color=col, marker=mk, ls=ls, lw=lw, ms=6.2, label=lbl)
    ax1.annotate(
        "Qwen3-8B .cfta:\n51.2% → 63.2% (+12 pp)",
        xy=(1, 63.2), xytext=(1.05, 86.0),
        arrowprops={"arrowstyle": "->", "color": "#c84b31", "lw": 1.3},
        fontsize=8.2, fontweight="bold", color="#991b1b",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fef2f2", "ec": "#f87171", "lw": 0.8},
    )
    ax1.annotate(
        "3 families rise on\nopaque .cfta (A→B):\nQwen3, OLMo-3, Llama-8B",
        xy=(1, 24.0), xytext=(1.22, 27.5),
        arrowprops={"arrowstyle": "->", "color": "#0077b6", "lw": 1.2},
        fontsize=7.9, fontweight="bold", color="#0c4a6e",
        bbox={"boxstyle": "round,pad=0.24", "fc": "#f0f9ff", "ec": "#38bdf8", "lw": 0.8},
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels([_tier_label(t) for t in tiers], fontsize=8.6)
    ax1.set_ylabel(".cfta Assembly Pass@1 (%, N = 125)")
    ax1.set_ylim(-2, 98)
    ax1.set_title("A. Assembly (.cfta) Across Shift Tiers: The Opaque Boost")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.0)

    # Panel B: Paired .cftl vs .cfta on Tier A vs Tier D for flagship Think vs No-Think pairs
    compare_models = [
        ("qwen3-14b-base",      "Qwen3-14B\n(Think)"),
        ("qwen3-8b-base",       "Qwen3-8B\n(Think)"),
        ("qwen3-8b-nothink",    "Qwen3-8B\n(No-Think)"),
        ("phi4-reasoning-plus", "Phi-4-reas+\n(Think)"),
        ("phi4-14b",            "Phi-4 14B\n(No-Think)"),
        ("olmo3-7b-think",      "OLMo-3-7B\n(Think)"),
        ("olmo3-7b-instruct",   "OLMo-3-7B\n(No-Think)"),
    ]
    present_cmp = [(k, lbl) for k, lbl in compare_models if k in arms]
    xc = np.arange(len(present_cmp))
    bw = 0.20
    series = [
        ("A", "cftl", "Tier A .cftl", "#1b4965", ""),
        ("D", "cftl", "Tier D .cftl", "#60a5fa", ""),
        ("A", "cfta", "Tier A .cfta", "#c84b31", "//"),
        ("D", "cfta", "Tier D .cfta", "#f59e0b", "//"),
    ]
    for si, (t, lang, lbl, col, hatch) in enumerate(series):
        vals = [_tier_pct(arms[k], t, lang=lang)[0] for k, _ in present_cmp]
        offs = (si - 1.5) * bw
        ax2.bar(
            xc + offs, vals, width=bw * 0.92, color=col, hatch=hatch,
            edgecolor="#ffffff", lw=0.6, label=lbl,
        )
    ax2.set_xticks(xc)
    ax2.set_xticklabels([lbl for _, lbl in present_cmp], fontsize=8.2)
    ax2.set_ylabel("Pass@1 (%, N = 125 per language)")
    ax2.set_ylim(0, 108)
    ax2.set_title("B. Declarative (.cftl) vs. Assembly (.cfta): Tier A vs. Tier D")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8.2)

    fig.suptitle(
        "Language Asymmetry & Cross-Family Opaque-Mnemonic Assembly Relief (Phase A Native BF16)",
        fontsize=13.2, fontweight="bold", y=0.98,
    )
    fig.subplots_adjust(left=0.055, right=0.985, top=0.87, bottom=0.25, wspace=0.16)
    fig.savefig(out_path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate cft-lmbench figures from results/*/summary.json")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out-dir", default="docs/figures")
    ap.add_argument("--mechanistic-json", default="docs/mechanistic_diagnostics.json")
    ap.add_argument("--friction-json", default="docs/reasoning_friction.json")
    ap.add_argument("--phase-a-mechanistic-json", default="docs/phase_a_mechanistic_diagnostics.json")
    ap.add_argument("--phase-a-friction-json", default="docs/phase_a_reasoning_friction.json")
    args = ap.parse_args(argv)

    root = Path(__file__).resolve().parents[1]
    res_dir = (root / args.results_dir).resolve()
    out_dir = (root / args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Keep the archived v1.0 baseline figures focused on v1_1k_* when Phase A v1_3_* runs are present.
    phase_a_arms = load_phase_a_all(res_dir)
    if phase_a_arms:
        summaries = load_summaries(res_dir, include_prefix="v1_1k_")
    else:
        summaries = load_summaries(res_dir)
    if not summaries and not phase_a_arms:
        print(f"ERROR: no summary.json files found under {res_dir}", file=sys.stderr)
        return 1

    _setup_style()
    n_figs = 0
    if summaries:
        plot_tier_profiles(summaries, out_dir / "tier_profiles.png")
        plot_difficulty_heatmaps(summaries, out_dir / "difficulty_heatmap.png")
        plot_tier_d_trap_and_tokens(summaries, out_dir / "tier_d_prior_trap.png")
        plot_family_breakdown(summaries, out_dir / "family_breakdown.png")
        n_figs += 4

    mech_p = (root / args.mechanistic_json).resolve()
    fric_p = (root / args.friction_json).resolve()
    if mech_p.is_file() and fric_p.is_file():
        plot_mechanistic_friction_and_slips(
            json.loads(mech_p.read_text(encoding="utf-8")),
            json.loads(fric_p.read_text(encoding="utf-8")),
            out_dir / "mechanistic_friction_and_slips.png",
        )
        n_figs += 1

    if phase_a_arms:
        pa_mech_p = (root / args.phase_a_mechanistic_json).resolve()
        pa_fric_p = (root / args.phase_a_friction_json).resolve()
        pa_mech = json.loads(pa_mech_p.read_text(encoding="utf-8")) if pa_mech_p.is_file() else None
        pa_fric = json.loads(pa_fric_p.read_text(encoding="utf-8")) if pa_fric_p.is_file() else None

        plot_phase_a_specialization_rigidity(phase_a_arms, pa_fric, out_dir / "phase_a_specialization_rigidity.png")
        plot_phase_a_scaling_and_compute_pairs(phase_a_arms, out_dir / "phase_a_scaling_and_compute_pairs.png")
        plot_phase_a_cross_family_leaderboard(phase_a_arms, pa_mech, out_dir / "phase_a_cross_family_leaderboard.png")
        plot_phase_a_opaque_cfta_and_languages(phase_a_arms, out_dir / "phase_a_opaque_cfta_and_languages.png")
        n_figs += 4

        if pa_mech is not None and pa_fric is not None:
            # Render the 3-panel mechanistic summary across all 28 Phase A arms (tall figure for 27 arms)
            plot_mechanistic_friction_and_slips(
                pa_mech,
                pa_fric,
                out_dir / "phase_a_mechanistic_diagnostics.png",
            )
            n_figs += 1

    print(
        f"Generated {n_figs} figures in {out_dir} "
        f"(legacy={len(summaries)}, phase_a={len(phase_a_arms)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
