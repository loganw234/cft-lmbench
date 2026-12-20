"""Unit tests for eval runner selection, offline scoring, Wilson CIs, and paired McNemar stats."""

from __future__ import annotations

import json
import math
from pathlib import Path

from cft_lmbench.authority import load_authority
from cft_lmbench.benchmark.suite import build_benchmark_v1
from cft_lmbench.eval.runner_api import _chat_completion_http, run_api_eval, select_tasks
from cft_lmbench.eval.runner_local import _count_generated_tokens, _verify_adapter_base_model, run_local_eval
from cft_lmbench.eval.score_file import score_completions_file
from cft_lmbench.eval.stats import (
    classify_row_bucket,
    exact_mcnemar_log10_p,
    exact_mcnemar_p,
    format_markdown_report,
    holm_bonferroni,
    summarize_records,
    wilson_ci,
)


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
    assert "Holm" in md


def test_a3_05_12_15_stats_wilson_mcnemar_holm_and_group_guards():
    """Exact Wilson endpoints/validation, no subnormal McNemar underflow, Holm-Bonferroni, and group guards."""
    import pytest

    # A3-15: exact 0 and 1 endpoints + domain validation
    r0, lo0, hi0 = wilson_ci(0, 10)
    assert r0 == 0.0 and lo0 == 0.0 and 0.0 < hi0 < 0.35
    r1, lo1, hi1 = wilson_ci(10, 10)
    assert r1 == 1.0 and hi1 == 1.0 and 0.65 < lo1 < 1.0
    with pytest.raises(ValueError):
        wilson_ci(-1, 10)
    with pytest.raises(ValueError):
        wilson_ci(11, 10)

    # A3-12: extreme discordant pair does not underflow to 0.0 and negative inputs raise
    p_ext = exact_mcnemar_p(3827, 1173)
    assert p_ext > 0.0
    log10_p = exact_mcnemar_log10_p(3827, 1173)
    assert log10_p < -300.0
    with pytest.raises(ValueError):
        exact_mcnemar_p(-1, 5)

    # A3-05: Holm-Bonferroni step-down exact math
    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.20})
    assert math.isclose(adj["a"], 0.04, rel_tol=1e-9)
    assert math.isclose(adj["c"], 0.09, rel_tol=1e-9)
    assert math.isclose(adj["b"], 0.09, rel_tol=1e-9)  # monotonicity clamp
    assert math.isclose(adj["d"], 0.20, rel_tol=1e-9)

    # A3-01: classify_row_bucket agrees with and without auth on cftl-check: and cftl-missing-required-op
    auth = load_authority()
    r_check = {"passed": False, "failure_code": "cftl-check:unknown-var", "prior_leakage": False, "language": "cftl", "tier": "A", "content": "```cftl\nsystem s\n```"}
    assert classify_row_bucket(r_check, auth=None) == "frontend_compile_or_asm_refusal"
    assert classify_row_bucket(r_check, auth=auth) == "frontend_compile_or_asm_refusal"
    r_req = {"passed": False, "failure_code": "cftl-missing-required-op", "prior_leakage": False, "language": "cftl", "tier": "A", "content": "```cftl\nsystem s\n```"}
    assert classify_row_bucket(r_req, auth=None) == "requirement_violation"
    assert classify_row_bucket(r_req, auth=auth) == "requirement_violation"


def test_a3_04_multi_sample_pass_at_k_duplicate_refusal_and_order_invariance():
    """k>1 stats must refuse duplicates, compute unbiased pass@k, and stay invariant to sample permutation."""
    import pytest

    base_rows = []
    perm_rows = []
    for i in range(20):
        # Tier A: 2/3 pass on first 16 tasks, 0/3 on last 4; Tier D: 0/3 on first 14, 1/3 on last 6
        a_res = [True, True, False] if i < 16 else [False, False, False]
        d_res = [False, False, False] if i < 14 else [True, False, False]
        for s in range(3):
            base_rows.append({"tier": "A", "task_id": f"t{i}", "language": "cftl", "family": "f", "difficulty": "L1", "sample_idx": s, "passed": a_res[s], "reward": float(a_res[s])})
            base_rows.append({"tier": "D", "task_id": f"t{i}", "language": "cftl", "family": "f", "difficulty": "L1", "sample_idx": s, "passed": d_res[s], "reward": float(d_res[s])})
        # Reverse sample indices on Tier D only
        for s in range(3):
            perm_rows.append({"tier": "A", "task_id": f"t{i}", "language": "cftl", "family": "f", "difficulty": "L1", "sample_idx": s, "passed": a_res[s], "reward": float(a_res[s])})
            perm_rows.append({"tier": "D", "task_id": f"t{i}", "language": "cftl", "family": "f", "difficulty": "L1", "sample_idx": s, "passed": d_res[2 - s], "reward": float(d_res[2 - s])})

    s1 = summarize_records(base_rows, model_name="m")
    s2 = summarize_records(perm_rows, model_name="m")
    assert s1["tiers"]["A"]["overall"]["samples_per_task"] == 3
    assert s1["tiers"]["A"]["overall"]["ci_method"] == "task_cluster_bootstrap"
    assert s1["tiers"]["A"]["overall"]["pass_at_k"] == pytest.approx(16 / 20)
    # Sample-index permutation MUST NOT alter paired task-level p-value
    assert s1["paired_mcnemar"]["A_vs_D"]["mcnemar_exact_p"] == s2["paired_mcnemar"]["A_vs_D"]["mcnemar_exact_p"]

    # Duplicate (tier, task_id, sample_idx) MUST be refused
    dup = list(base_rows) + [dict(base_rows[0])]
    with pytest.raises(ValueError, match="duplicate"):
        summarize_records(dup, model_name="m")


def test_a2_05_06_15_runner_and_score_file_hardening(tmp_path: Path, monkeypatch):
    """HTTP-200 error guard, pad==eos token counter, adapter mismatch refusal, and score_file duplicate refusal."""
    import io
    import urllib.request
    import pytest

    # A2-05: HTTP 200 carrying JSON {"error": ...} must raise RuntimeError
    class _FakeResp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return json.dumps({"error": {"message": "rate limited"}}).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _FakeResp())
    with pytest.raises(RuntimeError, match="rate limited"):
        _chat_completion_http(
            base_url="https://example.invalid/v1",
            api_key="k",
            model="x",
            system_prompt="sys",
            user_prompt="usr",
            max_tokens=64,
            temperature=0.0,
            timeout_s=5.0,
        )

    # A2-06: _count_generated_tokens when pad_id == eos_id + multi-EOS
    n_tok, hit_eos = _count_generated_tokens([10, 20, 2, 2, 2], eos_ids={2, 99}, pad_id=2)
    assert (n_tok, hit_eos) == (3, True)
    n_tok2, hit_eos2 = _count_generated_tokens([10, 20, 30, 40], eos_ids={2}, pad_id=2)
    assert (n_tok2, hit_eos2) == (4, False)

    # A2-06: _verify_adapter_base_model refuses mismatch
    ad_dir = tmp_path / "adapter"
    ad_dir.mkdir()
    (ad_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "Qwen/Qwen3-4B"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="does not match"):
        _verify_adapter_base_model(str(ad_dir), "Qwen/Qwen3-1.7B")
    _verify_adapter_base_model(str(ad_dir), "Qwen/Qwen3-4B")

    # A2-06: invalid tier rejected upfront before touching CUDA
    with pytest.raises(ValueError, match="unknown tier"):
        run_local_eval(model_name="Qwen/Qwen3-1.7B", out_dir=tmp_path / "lout", tiers=("Z",))

    # A2-15: score_completions_file refuses duplicate keys unless dedup_last=True
    task = build_benchmark_v1()[0]
    raw = tmp_path / "dup_raw.jsonl"
    r1 = {"tier": "A", "task_id": task.task_id, "sample_idx": 0, "content": f"```{task.language}\nBAD\n```"}
    r2 = {"tier": "A", "task_id": task.task_id, "sample_idx": 0, "content": f"```{task.language}\n{task.reference_canonical}```"}
    raw.write_text(json.dumps(r1) + "\n" + json.dumps(r2) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        score_completions_file(raw, out_dir=tmp_path / "s_fail", model_name="m")
    summ = score_completions_file(raw, out_dir=tmp_path / "s_ok", model_name="m", dedup_last=True)
    assert summ["tiers"]["A"]["overall"]["passed"] == 1
    assert summ["meta"]["source_file"] == "dup_raw.jsonl"
