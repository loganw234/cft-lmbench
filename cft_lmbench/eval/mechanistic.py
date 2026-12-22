"""Parallel CPU-only mechanistic diagnostics & hardened lmbench-v1.3 rescoring over archived runs.

Replays all archived `runs/v1_1k_*/completions.jsonl` completions through the pinned
`cft-fp256` authority under hardened `lmbench-v1.3` verification and produces mutually
consistent, mechanically reproducible JSON artifacts:

1. `mechanistic_diagnostics.json`:
   - Exact hardened v1.3 pass rates + Wilson 95% CIs + exact McNemar & Holm-Bonferroni
     adjusted p-values per model × tier (and cross-model family-wide Holm-Bonferroni).
   - Authority-backed 11-bucket mutually exclusive failure decomposition (`FAILURE_BUCKETS`).
   - Tier-D prior-interference decomposition into `passed`, `pure_prior_leakage`,
     `partial_prior_slip` (broken down by exact operator pair `add <-> sub`, `rdn <-> rup`,
     `sin <-> cos`, `ambiguous`, etc., and by language `.cftl` vs `.cfta`), and `other_failure`.
2. `reasoning_friction.json` (optional via `--out-friction`):
   - Runs `cft_lmbench.eval.friction.analyze_model_friction` directly on the identical
     hardened `lmbench-v1.3` rescored rows so pass/fail calibration, compute-tax bootstrap
     95% CIs, and Tier B/C in-trace canonical self-catch rates match `mechanistic_diagnostics.json`
     1-to-1.
3. `v1_0_vs_v1_3_rescore_delta.json` (optional via `--out-delta`):
   - Exact per-row audit of every `pass_to_fail` and `fail_to_pass` verdict change between
     the archived `completions.jsonl` verdicts and hardened `lmbench-v1.3`.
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
from ..benchmark.suite import SUITE_VERSION, build_benchmark_v1
from ..extract import extract_program
from ..tiers import ALL_TIER_IDS, build_seeded_tier_spec
from .friction import analyze_model_friction
from .stats import FAILURE_BUCKETS, classify_row_bucket, holm_bonferroni, summarize_records

# Tasks whose mathematical specification changed between archived lmbench-v1.0 transcripts
# and hardened lmbench-v1.2 (`cfta_loop_25`: 0.5x -> 1.5x; `cfta_mem_17`: slot 3 0.0 -> 1.0;
# `cftl_mix_07`: sin^2+cos^2+1 -> sin^2+2*cos^2+1). Only held at their archived v1.0 verdict
# when `--legacy-v1-0-hold-prompt-changed` is explicitly requested for historical replay (A3-06).
V1_0_PROMPT_CHANGED_TASKS: frozenset[str] = frozenset({
    "cfta_loop_25_minmax_envelope",
    "cfta_mem_17_two_pass_demean4",
    "cftl_mix_07_dag_trig_sqrt",
})

DEFAULT_RUN_LABELS: tuple[tuple[str, str], ...] = (
    ("deepseek-reasoner", "v1_1k_deepseek_reasoner"),
    ("qwen4-35b-a3b", "v1_1k_qwen4_35b_a3b_local"),
    ("deepseek-chat", "v1_1k_deepseek_chat"),
    ("qwen3-4b-base", "v1_1k_qwen3_4b_base"),
    ("qwen3-1.7b-base", "v1_1k_qwen3_1.7b_base"),
    ("qwen3-1.7b-cft-grpo", "v1_1k_qwen3_1.7b_cft_grpo"),
)

_WORKER_AUTH = None
_WORKER_TASKS = None


def _relativize_source_path(path: Path) -> str:
    """Return a clean repo-relative or runs-relative path with zero host-path leakage (A2-04/A3-17)."""
    parts = path.as_posix().split("/")
    for anchor in ("runs", "results", "artifacts"):
        if anchor in parts:
            idx = parts.index(anchor)
            return "/".join(parts[idx:])
    return path.name


def _init_worker(cft_fp256_dir: str | None) -> None:
    global _WORKER_AUTH, _WORKER_TASKS
    _WORKER_AUTH = load_authority(Path(cft_fp256_dir) if cft_fp256_dir else None)
    _WORKER_TASKS = {t.task_id: t for t in build_benchmark_v1()}


def _detect_run_meta(jsonl_path: Path) -> tuple[str, int | None]:
    """Read `reasoning_format` and optional `bijection_seed` from sibling `summary.json['meta']`."""
    sib = jsonl_path.parent / "summary.json"
    if sib.is_file():
        try:
            meta = json.loads(sib.read_text(encoding="utf-8")).get("meta") or {}
            rf = meta.get("reasoning_format")
            rf_out = rf.strip() if isinstance(rf, str) and rf.strip() else "auto"
            bs = meta.get("bijection_seed")
            bs_out = int(bs) if bs is not None else None
            return rf_out, bs_out
        except Exception:
            pass
    return "auto", None


def _score_chunk(payload: tuple[list[dict[str, Any]], bool, str, int | None]) -> list[dict[str, Any]]:
    rows, hold_v1_0_prompt_changed, reasoning_format, bijection_seed = payload
    assert _WORKER_AUTH is not None and _WORKER_TASKS is not None
    out: list[dict[str, Any]] = []
    for row in rows:
        tid = str(row["task_id"])
        tier = str(row["tier"]).upper()
        rescored = dict(row)
        rescored["tier"] = tier
        if hold_v1_0_prompt_changed and tid in V1_0_PROMPT_CHANGED_TASKS:
            ext = extract_program(
                str(row.get("content") or ""),
                expected_lang=str(row.get("language") or "cfta"),
                reasoning_format=reasoning_format,
                reasoning_text=row.get("reasoning_content") or row.get("reasoning"),
                finish_reason=row.get("finish_reason"),
            )
            if not ext.ok and ext.failure_code in ("truncated-output", "truncated-thinking"):
                rescored["passed"] = False
                rescored["reward"] = 0.0
                rescored["failure_code"] = ext.failure_code
                rescored["failure_detail"] = ext.failure_detail
                rescored["prior_leakage"] = False
            rescored["prior_slip_pair"] = None
            rescored["prior_slip_pairs"] = []
            rescored["bucket"] = classify_row_bucket(
                rescored, auth=_WORKER_AUTH, reasoning_format=reasoning_format
            )
            out.append(rescored)
            continue

        task = _WORKER_TASKS[tid]
        t_arg = (
            build_seeded_tier_spec(tier, task.language, seed=bijection_seed)
            if (bijection_seed is not None and tier in ("B", "C"))
            else tier
        )
        v = task.score(
            _WORKER_AUTH,
            str(row.get("content") or ""),
            tier=t_arg,
            reasoning_format=reasoning_format,
            reasoning_text=row.get("reasoning_content") or row.get("reasoning"),
            finish_reason=row.get("finish_reason"),
        )
        rescored["passed"] = bool(v.passed)
        rescored["reward"] = float(v.reward)
        rescored["failure_code"] = v.failure_code
        rescored["failure_detail"] = v.failure_detail
        rescored["prior_leakage"] = bool(v.prior_leakage)
        rescored["prior_slip_pair"] = v.prior_slip_pair
        rescored["prior_slip_pairs"] = list(v.prior_slip_pairs)
        rescored["metrics"] = v.metrics
        rescored["bucket"] = classify_row_bucket(
            rescored, auth=_WORKER_AUTH, reasoning_format=reasoning_format
        )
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
    for tier in ALL_TIER_IDS:
        if tier not in by_tier:
            continue
        counts = Counter(str(r["bucket"]) for r in by_tier[tier])
        out[tier] = {b: int(counts.get(b, 0)) for b in FAILURE_BUCKETS}
    return out


def _build_rescore_delta(
    loaded_runs: list[tuple[str, Path, list[dict[str, Any]]]],
    rescored_by_label: dict[str, list[dict[str, Any]]],
    *,
    hold_v1_0_prompt_changed: bool,
) -> dict[str, Any]:
    """Compare original archived verdicts against hardened rescored verdicts row-by-row."""
    tot_rows = 0
    tot_p2f = 0
    tot_f2p = 0
    tot_p2f_codes: Counter[str] = Counter()
    tot_f2p_old_codes: Counter[str] = Counter()
    models_out: dict[str, Any] = {}

    for label, path, orig_rows in loaded_runs:
        new_rows = rescored_by_label[label]
        p2f: list[dict[str, Any]] = []
        f2p: list[dict[str, Any]] = []
        m_p2f_codes: Counter[str] = Counter()
        m_f2p_codes: Counter[str] = Counter()
        tier_orig: dict[str, list[bool]] = defaultdict(list)
        tier_new: dict[str, list[bool]] = defaultdict(list)

        for o, n in zip(orig_rows, new_rows, strict=True):
            t = str(n["tier"])
            op = bool(o.get("passed"))
            np_ = bool(n.get("passed"))
            tier_orig[t].append(op)
            tier_new[t].append(np_)
            if op and not np_:
                code = str(n.get("failure_code") or "unknown")
                m_p2f_codes[code] += 1
                tot_p2f_codes[code] += 1
                p2f.append({
                    "tier": t,
                    "task_id": str(n["task_id"]),
                    "new_failure_code": code,
                    "new_failure_detail": str(n.get("failure_detail") or ""),
                })
            elif not op and np_:
                old_code = str(o.get("failure_code") or "unknown")
                m_f2p_codes[old_code] += 1
                tot_f2p_old_codes[old_code] += 1
                f2p.append({
                    "tier": t,
                    "task_id": str(n["task_id"]),
                    "old_failure_code": old_code,
                    "old_failure_detail": str(o.get("failure_detail") or ""),
                })

        tiers_summary: dict[str, Any] = {}
        for t in ALL_TIER_IDS:
            if t not in tier_orig:
                continue
            nt = len(tier_orig[t])
            o_pass = sum(tier_orig[t])
            n_pass = sum(tier_new[t])
            tiers_summary[t] = {
                "n": nt,
                "v1_0_passed": o_pass,
                "rescored_passed": n_pass,
                "v1_3_passed": n_pass,
                "v1_0_pct": round(100.0 * o_pass / nt, 2) if nt else 0.0,
                "rescored_pct": round(100.0 * n_pass / nt, 2) if nt else 0.0,
                "v1_3_pct": round(100.0 * n_pass / nt, 2) if nt else 0.0,
                "delta_count": n_pass - o_pass,
            }

        tot_rows += len(orig_rows)
        tot_p2f += len(p2f)
        tot_f2p += len(f2p)
        models_out[label] = {
            "source_file": _relativize_source_path(path),
            "n_rows": len(orig_rows),
            "pass_to_fail_count": len(p2f),
            "fail_to_pass_count": len(f2p),
            "flips_by_failure_code": dict(sorted(m_p2f_codes.items(), key=lambda kv: (-kv[1], kv[0]))),
            "fail_to_pass_by_old_failure_code": dict(sorted(m_f2p_codes.items(), key=lambda kv: (-kv[1], kv[0]))),
            "tiers": tiers_summary,
            "pass_to_fail": p2f,
            "fail_to_pass": f2p,
        }

    return {
        "schema_version": 2,
        "target_verifier_version": SUITE_VERSION,
        "held_v1_0_prompt_changed_tasks": (
            sorted(V1_0_PROMPT_CHANGED_TASKS) if hold_v1_0_prompt_changed else []
        ),
        "note": (
            "Offline rescore of archived lmbench-v1.0 completions under hardened lmbench-v1.3 "
            "(all v1.1/v1.2 hardening plus R1-05 register-zeroing ALU ablation fixing false negatives "
            "when valid programs reuse destination registers, R1-08 identity select copy exemption, "
            "R1-09 position-aware .cftl header word mapping, and R2-06/R2-10/R2-11 extractor hygiene). "
            "Historical replay holds the 3 tasks whose mathematical definitions changed between v1.0 "
            "and v1.2+ when --legacy-v1-0-hold-prompt-changed is set."
        ),
        "totals": {
            "n_rows": tot_rows,
            "pass_to_fail_count": tot_p2f,
            "fail_to_pass_count": tot_f2p,
            "flips_by_failure_code": dict(sorted(tot_p2f_codes.items(), key=lambda kv: (-kv[1], kv[0]))),
            "fail_to_pass_by_old_failure_code": dict(sorted(tot_f2p_old_codes.items(), key=lambda kv: (-kv[1], kv[0]))),
        },
        "models": models_out,
    }


def analyze_runs(
    run_specs: list[tuple[str, Path]],
    *,
    cft_fp256_dir: Path | None = None,
    workers: int = 4,
    bootstrap_n: int = 2000,
    seed: int = 20261219,
    hold_v1_0_prompt_changed: bool = False,
    return_delta: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]] | tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Rescore all given runs in parallel and build mechanistic + friction reports."""
    loaded_runs: list[tuple[str, Path, list[dict[str, Any]]]] = []
    run_formats: dict[str, str] = {}
    run_seeds: dict[str, int | None] = {}
    for label, path in run_specs:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        loaded_runs.append((label, path, rows))
        rf, bs = _detect_run_meta(path)
        run_formats[label] = rf
        run_seeds[label] = bs

    rescored_by_label: dict[str, list[dict[str, Any]]] = {}
    fp256_arg = str(cft_fp256_dir) if cft_fp256_dir else None

    if workers <= 1:
        _init_worker(fp256_arg)
        for label, _, rows in loaded_runs:
            rescored_by_label[label] = _score_chunk(
                (rows, hold_v1_0_prompt_changed, run_formats[label], run_seeds[label])
            )
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker, initargs=(fp256_arg,)
        ) as ex:
            for label, _, rows in loaded_runs:
                rf = run_formats[label]
                bs = run_seeds[label]
                chunk_size = max(16, (len(rows) + workers * 2 - 1) // (workers * 2))
                chunks = [
                    (rows[i : i + chunk_size], hold_v1_0_prompt_changed, rf, bs)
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
        # Rows already carry authority-verified `bucket`; summarize_records honors it directly
        # and agrees 1-to-1 with `_bucket_matrix(rrows)` (enforced below, A2-01/A3-01).
        rf = run_formats[label]
        summary = summarize_records(rrows, model_name=label, reasoning_format=rf)
        bmat = _bucket_matrix(rrows)
        for t, tinfo in summary["tiers"].items():
            expected_nonzero = {b: c for b, c in bmat[t].items() if c > 0}
            if tinfo["failure_buckets"] != expected_nonzero:
                raise RuntimeError(
                    f"failure_buckets mismatch on {label} Tier {t}: "
                    f"{tinfo['failure_buckets']} != {expected_nonzero}"
                )
        td_detail = _tier_d_breakdown(rrows)
        if td_detail.get("partial_slip_by_pair"):
            agg_pair_counts.update(td_detail["partial_slip_by_pair"])
        mech_models[label] = {
            "source_file": _relativize_source_path(path),
            "n_rows": len(rrows),
            "tiers": summary["tiers"],
            "paired_mcnemar": summary["paired_mcnemar"],
            "failure_buckets_by_tier": bmat,
            "tier_d_prior_decomposition": td_detail,
        }
        friction_models[label] = analyze_model_friction(
            rrows, model_name=label, n_boot=bootstrap_n, seed=seed, reasoning_format=rf
        )

    # Cross-model family-wide Holm-Bonferroni adjustment across all (model, tier-pair) tests (A3-05)
    all_raw_p: dict[str, float] = {}
    for label, mdata in mech_models.items():
        for pair, pinfo in mdata["paired_mcnemar"].items():
            all_raw_p[f"{label}::{pair}"] = float(pinfo["mcnemar_exact_p"])
    fam_holm = holm_bonferroni(all_raw_p)
    for label, mdata in mech_models.items():
        for pair, pinfo in mdata["paired_mcnemar"].items():
            pinfo["mcnemar_family_holm_p"] = fam_holm[f"{label}::{pair}"]

    mech_report = {
        "schema_version": 2,
        "scoring_version": SUITE_VERSION,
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
        "schema_version": 2,
        "scoring_version": SUITE_VERSION,
        "held_v1_0_prompt_changed_tasks": sorted(V1_0_PROMPT_CHANGED_TASKS) if hold_v1_0_prompt_changed else [],
        "bootstrap_n": bootstrap_n,
        "seed": seed,
        "models": friction_models,
    }
    if return_delta:
        delta_report = _build_rescore_delta(
            loaded_runs,
            rescored_by_label,
            hold_v1_0_prompt_changed=hold_v1_0_prompt_changed,
        )
        return mech_report, friction_report, delta_report
    return mech_report, friction_report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Run hardened mechanistic diagnostics & reasoning-friction analysis on evaluation runs."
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
    p.add_argument(
        "--legacy-v1-0-hold-prompt-changed",
        action="store_true",
        help="Hold the 3 v1.0->v1.2 mathematically changed tasks at their archived v1.0 verdicts (historical replay only).",
    )
    p.add_argument("--out-mechanistic", type=Path, required=True)
    p.add_argument("--out-friction", type=Path, default=None)
    p.add_argument("--out-delta", type=Path, default=None)
    args = p.parse_args(argv)

    run_specs: list[tuple[str, Path]] = []
    if args.run:
        for item in args.run:
            if "=" not in item:
                raise SystemExit(f"expected --run LABEL=PATH, got {item!r}")
            label, path_str = item.split("=", 1)
            run_specs.append((label.strip(), Path(path_str.strip())))
    else:
        for label, dirname in DEFAULT_RUN_LABELS:
            cand = args.runs_root / dirname / "completions.jsonl"
            if cand.is_file():
                run_specs.append((label, cand))

    if not run_specs:
        raise SystemExit(f"No completion files found under {args.runs_root}")

    if args.out_delta is not None:
        mech_report, friction_report, delta_report = analyze_runs(
            run_specs,
            cft_fp256_dir=args.cft_fp256_dir,
            workers=args.workers,
            bootstrap_n=args.bootstrap_n,
            seed=args.seed,
            hold_v1_0_prompt_changed=args.legacy_v1_0_hold_prompt_changed,
            return_delta=True,
        )
    else:
        mech_report, friction_report = analyze_runs(
            run_specs,
            cft_fp256_dir=args.cft_fp256_dir,
            workers=args.workers,
            bootstrap_n=args.bootstrap_n,
            seed=args.seed,
            hold_v1_0_prompt_changed=args.legacy_v1_0_hold_prompt_changed,
        )
        delta_report = None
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
    if args.out_delta is not None and delta_report is not None:
        args.out_delta.parent.mkdir(parents=True, exist_ok=True)
        args.out_delta.write_text(
            json.dumps(delta_report, indent=2, sort_keys=False) + "\n",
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
                "out_delta": str(args.out_delta) if args.out_delta else None,
                "delta_totals": delta_report["totals"] if delta_report else None,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
