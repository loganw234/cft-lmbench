"""Freeze and verify the 250-task × 4-tier (1,000-instance) benchmark_lmbench_v1 manifest.

Mechanically verifies EVERY ONE of the 250 tasks in parallel against pinned cft-fp256:
1. Translated reference solution PASSES all 4 tiers (A, B, C, D) bit-exact.
2. All 4 tiers produce the EXACT same canonical_hash.
3. Untranslated canonical reference FAILS Tier B and Tier C with `canonical-token-leak`.
4. Untranslated canonical reference FAILS Tier D with `prior_leakage=True`
   (proving 100% of tasks activate the Tier D false-prior trap — zero no-op tasks!).
5. 0% canonical hash overlap with `cft-fp256/programs/` and 0 duplicate hashes within suite.
6. Writes or validates `benchmark_lmbench_v1_manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys

from ..authority import CFT_FP256_COMMIT, TIER_IDS, load_authority
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256, prompt_sha256_by_tier
from ..tiers import ALL_TIER_IDS, get_tier_spec, present_tier_d_pairs
from .suite import SUITE_VERSION, build_benchmark_v1
from .types import DIFFICULTIES

MANIFEST_PATH = Path(__file__).resolve().parent / "benchmark_lmbench_v1_manifest.json"

# Per-worker cached state for fast parallel verification.
_WORKER_AUTH = None
_WORKER_TASKS = None


def _init_worker() -> None:
    global _WORKER_AUTH, _WORKER_TASKS
    _WORKER_AUTH = load_authority()
    _WORKER_TASKS = {t.task_id: t for t in build_benchmark_v1()}


def _verify_one_task(task_id: str) -> tuple[dict[str, object] | None, str | None]:
    auth = _WORKER_AUTH
    task = _WORKER_TASKS[task_id]

    try:
        tier_hashes: dict[str, str] = {}
        for tier in ALL_TIER_IDS:
            surf = task.reference_for_tier(tier)
            v = task.score(auth, f"```{task.language}\n{surf}```", tier=tier)
            if not v.passed:
                return None, (
                    f"task {task.task_id} Tier {tier} reference FAILED: "
                    f"code={v.failure_code} detail={v.failure_detail}"
                )
            if v.prior_leakage:
                return None, f"task {task.task_id} Tier {tier} passing reference flagged prior_leakage"
            tier_hashes[tier] = v.canonical_hash or ""

        if len(set(tier_hashes.values())) != 1 or not tier_hashes["A"]:
            return None, f"task {task.task_id} canonical_hash diverged across tiers: {tier_hashes}"

        for leak_tier in ("B", "C"):
            vl = task.score(auth, f"```{task.language}\n{task.reference_canonical}```", tier=leak_tier)
            if vl.passed or vl.failure_code != "canonical-token-leak":
                return None, (
                    f"task {task.task_id} failed Tier {leak_tier} leak contrast control: "
                    f"passed={vl.passed} code={vl.failure_code} detail={vl.failure_detail}"
                )

        vd = task.score(auth, f"```{task.language}\n{task.reference_canonical}```", tier="D")
        if vd.passed or not vd.prior_leakage:
            return None, (
                f"task {task.task_id} failed Tier D false-prior contrast control "
                f"(must fail Tier D and flag prior_leakage=True): "
                f"passed={vd.passed} code={vd.failure_code} prior_leakage={vd.prior_leakage}"
            )

        return {
            "task_id": task.task_id,
            "language": task.language,
            "family": task.family,
            "difficulty": task.difficulty,
            "prompt_sha256": hashlib.sha256(task.prompt.encode("utf-8")).hexdigest(),
            "canonical_hash": tier_hashes["A"],
            "tier_d_trap_code": vd.failure_code,
            "tier_d_prior_leakage_verified": True,
        }, None
    except Exception as exc:
        return None, f"task {task_id} crashed: {type(exc).__name__}: {exc}"


def _heldout_program_hashes(auth) -> set[str]:
    """Hash all held-out programs under cft-fp256/programs/ to guarantee 0% overlap."""
    hashes: set[str] = set()
    prog_dir = auth.repo_root / "programs"
    if not prog_dir.is_dir():
        return hashes
    for p in sorted(prog_dir.rglob("*.cftl")):
        try:
            sys_obj = auth.lang.compile_text(p.read_bytes(), str(p))
            hashes.add(hashlib.sha256(sys_obj.graph.to_bytes()).hexdigest())
        except Exception:
            pass
    for p in sorted(prog_dir.rglob("*.cfta")):
        try:
            img = auth.asm.assemble_image(p.read_bytes(), str(p))
            hashes.add(hashlib.sha256(img.to_bytes()).hexdigest())
        except Exception:
            pass
    return hashes


def compute_manifest(*, workers: int | None = None) -> dict[str, object]:
    auth = load_authority()
    heldout = _heldout_program_hashes(auth)
    tasks = build_benchmark_v1()
    task_ids = [t.task_id for t in tasks]

    n_workers = workers if workers is not None else min(os.cpu_count() or 4, 12)
    if n_workers <= 1:
        _init_worker()
        results = [_verify_one_task(tid) for tid in task_ids]
    else:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_worker) as pool:
            results = list(pool.map(_verify_one_task, task_ids))

    errors = [err for _, err in results if err is not None]
    if errors:
        raise RuntimeError(f"{len(errors)} task verification error(s):\n  " + "\n  ".join(errors))
    records = [rec for rec, _ in results if rec is not None]

    seen_hashes: dict[str, str] = {}
    for rec in records:
        tid = str(rec["task_id"])
        chash = str(rec["canonical_hash"])
        if chash in heldout:
            raise RuntimeError(f"task {tid} collides with held-out cft-fp256/programs/")
        if chash in seen_hashes:
            raise RuntimeError(f"task {tid} duplicates canonical_hash of {seen_hashes[chash]}")
        seen_hashes[chash] = tid

    by_diff = Counter(str(r["difficulty"]) for r in records)
    by_family = Counter(str(r["family"]) for r in records)
    by_lang = Counter(str(r["language"]) for r in records)

    pair_coverage: dict[str, dict[str, int]] = {"cftl": {}, "cfta": {}}
    for t in tasks:
        for pair in present_tier_d_pairs(t.reference_canonical, t.language):
            label = f"{pair[0]} <-> {pair[1]}"
            pair_coverage[t.language][label] = pair_coverage[t.language].get(label, 0) + 1
    pair_coverage = {lang: dict(sorted(d.items())) for lang, d in pair_coverage.items()}

    return {
        "suite_version": SUITE_VERSION,
        "authority_commit": CFT_FP256_COMMIT,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "prompt_sha256_by_tier": prompt_sha256_by_tier(),
        "tier_spec_sha256": {
            f"{t}:{lang}": get_tier_spec(t, lang).sha256()
            for t in ALL_TIER_IDS
            for lang in ("cftl", "cfta")
        },
        "n_base_tasks": len(records),
        "n_paired_instances": len(records) * len(TIER_IDS),
        "by_language": dict(sorted(by_lang.items())),
        "by_difficulty": {d: by_diff.get(d, 0) for d in DIFFICULTIES},
        "by_family": dict(sorted(by_family.items())),
        "tier_d_pair_coverage": pair_coverage,
        "heldout_programs_checked": len(heldout),
        "tasks": records,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze or check 250-task benchmark_lmbench_v1 manifest")
    ap.add_argument("--check", action="store_true", help="Verify existing manifest matches computed manifest")
    ap.add_argument("--workers", type=int, default=None, help="Parallel verification workers")
    args = ap.parse_args(argv)

    manifest = compute_manifest(workers=args.workers)
    rendered = json.dumps(manifest, indent=2) + "\n"

    if args.check:
        if not MANIFEST_PATH.exists():
            print(f"ERROR: manifest missing: {MANIFEST_PATH}", file=sys.stderr)
            return 1
        actual = MANIFEST_PATH.read_text(encoding="utf-8")
        if actual != rendered:
            print(f"ERROR: manifest drift detected in {MANIFEST_PATH}", file=sys.stderr)
            return 1
        print(
            f"benchmark_lmbench_v1: OK ({manifest['n_base_tasks']} base tasks × 4 tiers = "
            f"{manifest['n_paired_instances']} paired instances, difficulties={manifest['by_difficulty']}, "
            f"100% Tier-B/C leak & Tier-D trap verified, 0/{manifest['heldout_programs_checked']} held-out overlap)"
        )
        return 0

    MANIFEST_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(
        f"wrote {MANIFEST_PATH} ({manifest['n_base_tasks']} base tasks × 4 tiers = "
        f"{manifest['n_paired_instances']} paired instances, difficulties={manifest['by_difficulty']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
