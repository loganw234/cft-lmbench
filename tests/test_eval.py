"""Unit tests for eval runner selection, offline scoring, Wilson CIs, and paired McNemar stats."""

from __future__ import annotations

import json
import math
from pathlib import Path

from cft_lmbench.benchmark.suite import build_benchmark_v1
from cft_lmbench.eval.runner_api import select_tasks
from cft_lmbench.eval.score_file import score_completions_file
from cft_lmbench.eval.stats import exact_mcnemar_p, format_markdown_report, summarize_records, wilson_ci


def test_wilson_ci_and_mcnemar_exact():
    rate, lo, hi = wilson_ci(125, 250)
    assert math.isclose(rate, 0.5)
    assert 0.43 < lo < 0.445
    assert 0.555 < hi < 0.57

    # Exact symmetric McNemar: 10 vs 0 discordant -> 2 * (0.5**10) = 1/512
    assert math.isclose(exact_mcnemar_p(10, 0), 2.0 * (0.5 ** 10), rel_tol=1e-12)
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(5, 5) == 1.0


def test_select_tasks_balanced_smoke_cut():
    items = select_tasks(tiers=("A", "B", "C", "D"), limit_per_tier=8)
    assert len(items) == 32
    by_tier = {}
    for tier, task in items:
        by_tier.setdefault(tier, []).append(task.task_id)
    # Every tier MUST receive the exact same paired task IDs
    assert by_tier["A"] == by_tier["B"] == by_tier["C"] == by_tier["D"]
    # Balanced across both languages and all 4 difficulty strata
    tasks_a = [t for tier, t in items if tier == "A"]
    assert len({t.language for t in tasks_a}) == 2
    assert len({t.difficulty for t in tasks_a}) == 4


def test_offline_scorer_detects_prior_leakage_and_canonical_leak(tmp_path: Path):
    tasks = build_benchmark_v1()[:4]
    raw_path = tmp_path / "raw.jsonl"
    rows = []
    for t in tasks:
        # Tier A: correct canonical -> PASS
        rows.append({"tier": "A", "task_id": t.task_id, "content": f"```{t.language}\n{t.reference_canonical}```"})
        # Tier B: untranslated canonical -> FAIL (canonical-token-leak)
        rows.append({"tier": "B", "task_id": t.task_id, "content": f"```{t.language}\n{t.reference_canonical}```"})
        # Tier D: untranslated canonical -> FAIL with prior_leakage=True
        rows.append({"tier": "D", "task_id": t.task_id, "content": f"```{t.language}\n{t.reference_canonical}```"})
    raw_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = score_completions_file(raw_path, out_dir=tmp_path / "out", model_name="synthetic-prior-model")
    assert summary["tiers"]["A"]["overall"]["pass_rate"] == 1.0
    assert summary["tiers"]["B"]["overall"]["pass_rate"] == 0.0
    assert summary["tiers"]["B"]["overall"]["canonical_token_leaks"] == 4
    assert summary["tiers"]["D"]["overall"]["pass_rate"] == 0.0
    assert summary["tiers"]["D"]["overall"]["prior_leakage_rate"] == 1.0
    assert summary["paired_mcnemar"]["A_vs_D"]["delta_pp_second_minus_first"] == -100.0

    md = format_markdown_report(summary)
    assert "synthetic-prior-model" in md
    assert "A_vs_D" in md
