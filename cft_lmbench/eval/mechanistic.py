"""Parallel CPU-only mechanistic diagnostics & hardened v1.1 rescoring over archived runs.

Replays all archived `runs/v1_1k_*/completions.jsonl` completions through the pinned
`cft-fp256` authority under hardened `lmbench-v1.1` verification and produces two
mutually consistent, mechanically reproducible JSON artifacts:

1. `mechanistic_diagnostics.json`:
   - Exact hardened v1.1 pass rates + Wilson 95% CIs + exact McNemar p-values per model × tier.
   - Authority-backed 11-bucket mutually exclusive failure decomposition (`FAILURE_BUCKETS`).
   - Tier-D prior-interference decomposition into `passed`, `pure_prior_leakage`,
     `partial_prior_slip` (broken down by exact operator pair `add<->sub`, `rdn<->rup`,
     `sin<->cos`, etc., and by language `.cftl` vs `.cfta`), and `other_failure`.
2. `reasoning_friction.json` (optional via `--out-friction`):
   - Runs `cft_lmbench.eval.friction.analyze_model_friction` directly on the identical
     hardened `lmbench-v1.1` rescored rows so pass/fail calibration, compute-tax bootstrap
     95% CIs, and Tier B/C in-trace canonical self-catch rates match `mechanistic_diagnostics.json`
     1-to-1.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from typing import Any

from ..authority import CFT_FP256_COMMIT, CFT_FP256_PYTHON_TREE, LANGUAGES, load_authority
from ..benchmark.suite import build_benchmark_v1
from ..extract import extract_program
from .friction import analyze_model_friction
from .stats import FAILURE_BUCKETS, classify_row_bucket, summarize_records

# Tasks whose prompt specification changed between lmbench-v1.0 and lmbench-v1.1
# (cfta_loop_25_minmax_envelope changed recurrence 0.5x -> 1.5x); held at v1.0 verdict
# during offline historical v1.0 replay (still checked for finish_reason=='length'),
# matching docs/v1_0_vs_v1_1_rescore_delta.json 1-to-1.
V1_0_PROMPT_CHANGED_TASKS: frozenset[str] = frozenset({"cfta_loop_25_minmax_envelope"})

DEFAULT_RUN_LABELS: tuple[tuple[str, str], ...] = (
    ("deepseek-reasoner", "v1_1k_deepseek_reasoner"),
    ("qwen4-35b-a3b-local", "v1_1k_qwen4_35b_a3b_local"),
    ("deepseek-chat", "v1_1k_deepseek_chat"),
    ("qwen3-4b-base", "v1_1k_qwen3_4b_base"),
    ("qwen3-1.7b-base", "v1_1k_qwen3_1.7b_base"),
    ("qwen3-1.7b-cft-grpo", "v1_1k_qwen3_1.7b_cft_grpo"),
)

_WORKER_AUTH = None
_WORKER_TASKS = None


def _init_worker(cft_fp256_dir: str | None) -> None:
    global _WORKER_AUTH, _WORKER_TASKS
    _WORKER_AUTH = load_authority(Path(cft_fp256_dir) if cft_fp256_dir else None)
    _WORKER_TASKS = {t.task_id: t for t in build_benchmark_v1()}


def _score_chunk(payload: tuple[list[dict[str, Any]], bool]) -> list[dict[str, Any]]:
    rows, hold_v1_0_prompt_changed = payload
    assert _WORKER_AUTH is not None and _WORKER_TASKS is not None
    out: list[dict[str, Any]] = []
    for row in rows:
        tid = str(row["task_id"])
        tier = str(row["tier"])
        rescored = dict(row)
        if hold_v1_0_prompt_changed and tid in V1_0_PROMPT_CHANGED_TASKS:
            ext = extract_program(
                str(row.get("content") or ""),
                expected_lang=str(row.get("language") or "cfta"),
                reasoning_text=row.get("reasoning_content"),
                finish_reason=row.get("finish_reason"),
            )
            if not ext.ok and ext.failure_code in ("truncated-output", "truncated-thinking"):
                rescored["passed"] = False
                rescored["reward"] = 0.0
                rescored["failure_code"] = ext.failure_code
                rescored["failure_detail"] = ext.failure_detail
                rescored["prior_leakage"] = False
            rescored["prior_slip_pair"] = None
            rescored["bucket"] = classify_row_bucket(rescored, auth=_WORKER_AUTH)
            out.append(rescored)
            continue

        task = _WORKER_TASKS[tid]
        v = task.score(
            _WORKER_AUTH,
            str(row.get("content") or ""),
            tier=tier,
            reasoning_text=row.get("reasoning_content"),
            finish_reason=row.get("finish_reason"),
        )
        rescored["passed"] = bool(v.passed)
        rescored["reward"] = float(v.reward)
        rescored["failure_code"] = v.failure_code
        rescored["failure_detail"] = v.failure_detail
        rescored["prior_leakage"] = bool(v.prior_leakage)
        rescored["prior_slip_pair"] = v.prior_slip_pair
        rescored["bucket"] = classify_row_bucket(rescored, auth=_WORKER_AUTH)
        out.append(rescored)
    return out


def _tier_d_breakdown(rows: list[dict[str, Any]]) -> dict[str, Any]:
    td = [r for r in rows if r.get("tier") == "D"]
    n = len(td)
    if n == 0:
        return {"n": 0}
    passed = sum(1 for r in td if r["passed"])
    pure_leak = sum(1 for r in td if not r["passed"] and r.get("prior_leakage"))
    partial_slip = sum(1 for r in td if not r["passed"] and not r.get("prior_leakage") and r.get("prior_slip_pair"))
    n_fail = n - passed
    other_fail = n_fail - pure_leak - partial_slip

    pair_counts = Counter(
        str(r["prior_slip_pair"])
        for r in td
        if not r["passed"] and not r.get("prior_leakage") and r.get("prior_slip_pair")
    )
    by_lang: dict[str, Any] = {}
    for lang in LANGUAGES:
        sub = [r for r in td if r.get("language") == lang]
        sn = len(sub)
        sp = sum(1 for r in sub if r["passed"])
        sl = sum(1 for r in sub if not r["passed"] and r.get("prior_leakage"))
        ss = sum(1 for r in sub if not r["passed"] and not r.get("prior_leakage") and r.get("prior_slip_pair"))
        sf = sn - sp
        lpairs = Counter(
            str(r["prior_slip_pair"])
            for r in sub
            if not r["passed"] and not r.get("prior_leakage") and r.get("prior_slip_pair")
        )
        by_lang[lang] = {
            "n": sn,
            "passed": sp,
            "failed": sf,
            "pure_prior_leakage": sl,
            "partial_prior_slip": ss,
            "combined_prior_attributed": sl + ss,
            "other_failure": sf - sl - ss,
            "prior_attributed_share_of_failures": round((sl + ss) / sf, 6) if sf else 0.0,
            "partial_slip_by_pair": dict(sorted(lpairs.items(), key=lambda kv: (-kv[1], kv[0]))),
        }

    return {
        "n": n,
        "passed": passed,
        "failed": n_fail,
        "pure_prior_leakage": pure_leak,
        "partial_prior_slip": partial_slip,
        "combined_prior_attributed": pure_leak + partial_slip,
        "other_failure": other_fail,
        "pure_prior_leakage_rate": round(pure_leak / n, 6),
        "partial_prior_slip_rate": round(partial_slip / n, 6),
        "combined_prior_rate": round((pure_leak + partial_slip) / n, 6),
        "pure_share_of_failures": round(pure_leak / n_fail, 6) if n_fail else 0.0,
        "partial_share_of_failures": round(partial_slip / n_fail, 6) if n_fail else 0.0,
        "combined_share_of_failures": round((pure_leak + partial_slip) / n_fail, 6) if n_fail else 0.0,
        "partial_slip_by_pair": dict(sorted(pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
        "by_language": by_lang,
    }


def _bucket_matrix(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    by_tier: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_tier[str(r["tier"])].append(r)
    out: dict[str, dict[str, int]] = {}
    for tier in sorted(by_tier):
        counts = Counter(str(r["bucket"]) for r in by_tier[tier])
        out[tier] = {b: int(counts.get(b, 0)) for b in FAILURE_BUCKETS}
    return out


def analyze_runs(
    run_specs: list[tuple[str, Path]],
    *,
    cft_fp256_dir: Path | None = None,
    workers: int = 4,
    bootstrap_n: int = 2000,
    seed: int = 20261219,
    hold_v1_0_prompt_changed: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Rescore all given runs in parallel and build mechanistic + friction reports."""
    loaded_runs: list[tuple[str, Path, list[dict[str, Any]]]] = []
    for label, path in run_specs:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        loaded_runs.append((label, path, rows))

    rescored_by_label: dict[str, list[dict[str, Any]]] = {}
    fp256_arg = str(cft_fp256_dir) if cft_fp256_dir else None

    if workers <= 1:
        _init_worker(fp256_arg)
        for label, _, rows in loaded_runs:
            rescored_by_label[label] = _score_chunk((rows, hold_v1_0_prompt_changed))
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(fp256_arg,)
        ) as ex:
            for label, _, rows in loaded_runs:
                chunk_size = max(16, (len(rows) + workers * 2 - 1) // (workers * 2))
                chunks = [
                    (rows[i : i + chunk_size], hold_v1_0_prompt_changed)
                    for i in range(0, len(rows), chunk_size)
                ]
                rescored_rows: list[dict[str, Any]] = []
                for done_chunk in ex.map(_score_chunk, chunks):
                    rescored_rows.extend(done_chunk)
                rescored_by_label[label] = rescored_rows

    mech_models: dict[str, Any] = {}
    friction_models: dict[str, Any] = {}
    agg_pair_counts: Counter[str] = Counter()
    total_rows = 0

    for label, path, _ in loaded_runs:
        rrows = rescored_by_label[label]
        total_rows += len(rrows)
        summary = summarize_records(rrows, model_name=label)
        td_detail = _tier_d_breakdown(rrows)
        if td_detail.get("partial_slip_by_pair"):
            agg_pair_counts.update(td_detail["partial_slip_by_pair"])
        mech_models[label] = {
            "source_file": path.as_posix(),
            "n_rows": len(rrows),
            "tiers": summary["tiers"],
            "paired_mcnemar": summary["paired_mcnemar"],
            "failure_buckets_by_tier": _bucket_matrix(rrows),
            "tier_d_prior_decomposition": td_detail,
        }
        friction_models[label] = analyze_model_friction(
            rrows, model_name=label, n_boot=bootstrap_n, seed=seed
        )

    mech_report = {
        "schema_version": 1,
        "scoring_version": "lmbench-v1.1",
        "held_v1_0_prompt_changed_tasks": sorted(V1_0_PROMPT_CHANGED_TASKS) if hold_v1_0_prompt_changed else [],
        "authority_commit": CFT_FP256_COMMIT,
        "authority_python_tree": CFT_FP256_PYTHON_TREE,
        "failure_buckets_order": list(FAILURE_BUCKETS),
        "total_rows_analyzed": total_rows,
        "aggregate_tier_d_partial_slip_by_pair": dict(
            sorted(agg_pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "models": mech_models,
    }
    friction_report = {
        "schema_version": 1,
        "scoring_version": "lmbench-v1.1",
        "held_v1_0_prompt_changed_tasks": sorted(V1_0_PROMPT_CHANGED_TASKS) if hold_v1_0_prompt_changed else [],
        "bootstrap_n": bootstrap_n,
        "seed": seed,
        "models": friction_models,
    }
    return mech_report, friction_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Run hardened v1.1 mechanistic diagnostics & reasoning-friction analysis on archived runs."
    )
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument(
        "--run",
        action="append",
        default=[],
        help="Optional explicit LABEL=PATH_TO_JSONL (overrides default 6 archived v1_1k runs).",
    )
    p.add_argument("--cft-fp256-dir", type=Path, default=None)
    p.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 4))))
    p.add_argument("--bootstrap-n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20261219)
    p.add_argument("--out-mechanistic", type=Path, required=True)
    p.add_argument("--out-friction", type=Path, default=None)
    args = p.parse_args(argv)

    run_specs: list[tuple[str, Path]] = []
    if args.run:
        for item in args.run:
            label, path_str = item.split("=", 1)
            run_specs.append((label.strip(), Path(path_str.strip())))
    else:
        for label, dirname in DEFAULT_RUN_LABELS:
            cand = args.runs_root / dirname / "completions.jsonl"
            if cand.is_file():
                run_specs.append((label, cand))

    if not run_specs:
        raise SystemExit(f"No completion files found under {args.runs_root}")

    mech_report, friction_report = analyze_runs(
        run_specs,
        cft_fp256_dir=args.cft_fp256_dir,
        workers=args.workers,
        bootstrap_n=args.bootstrap_n,
        seed=args.seed,
    )
    args.out_mechanistic.parent.mkdir(parents=True, exist_ok=True)
    args.out_mechanistic.write_text(
        json.dumps(mech_report, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    if args.out_friction is not None:
        args.out_friction.parent.mkdir(parents=True, exist_ok=True)
        args.out_friction.write_text(
            json.dumps(friction_report, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    print(
        json.dumps(
            {
                "ok": True,
                "total_rows_analyzed": mech_report["total_rows_analyzed"],
                "models": list(mech_report["models"].keys()),
                "aggregate_tier_d_partial_slip_by_pair": mech_report[
                    "aggregate_tier_d_partial_slip_by_pair"
                ],
                "out_mechanistic": str(args.out_mechanistic),
                "out_friction": str(args.out_friction) if args.out_friction else None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
