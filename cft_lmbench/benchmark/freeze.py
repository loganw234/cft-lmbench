"""Freeze and verify the 60-task × 4-tier (240-instance) benchmark_lmbench_v1 manifest.

Mechanically verifies EVERY task against the pinned cft-fp256 authority:
1. Translated reference solution PASSES all 4 tiers (A, B, C, D) bit-exact.
2. Untranslated canonical reference FAILS Tier B and Tier C with `canonical-token-leak`.
3. Untranslated canonical reference FAILS Tier D with `oracle-mismatch` AND `prior_leakage=True`
   (proving 100% of tasks activate the Tier D false-prior trap — zero no-op tasks!).
4. 0% canonical hash overlap with `cft-fp256/programs/`.
5. Writes or validates `benchmark_lmbench_v1_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from ..authority import CFT_FP256_COMMIT, TIER_IDS, load_authority
from ..prompts import PROMPT_VERSION, prompt_bundle_sha256
from ..tiers import get_tier_spec
from .suite import SUITE_VERSION, build_benchmark_v1

MANIFEST_PATH = Path(__file__).resolve().parent / "benchmark_lmbench_v1_manifest.json"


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


def compute_manifest() -> dict[str, object]:
    auth = load_authority()
    heldout = _heldout_program_hashes(auth)
    tasks = build_benchmark_v1()

    records = []
    seen_hashes: set[str] = set()

    for task in tasks:
        tier_hashes: dict[str, str] = {}
        # 1. Verify translated reference passes ALL 4 tiers
        for tier in TIER_IDS:
            surf = task.reference_for_tier(tier)
            v = task.score(auth, f"```{task.language}\n{surf}```", tier=tier)
            if not v.passed:
                raise RuntimeError(
                    f"task {task.task_id} Tier {tier} reference FAILED: "
                    f"code={v.failure_code} detail={v.failure_detail}"
                )
            if v.prior_leakage:
                raise RuntimeError(f"task {task.task_id} Tier {tier} passing reference flagged prior_leakage")
            tier_hashes[tier] = v.canonical_hash or ""

        # All 4 tiers must map to the EXACT same canonical hash!
        if len(set(tier_hashes.values())) != 1 or not tier_hashes["A"]:
            raise RuntimeError(f"task {task.task_id} canonical_hash diverged across tiers: {tier_hashes}")

        chash = tier_hashes["A"]
        if chash in heldout:
            raise RuntimeError(f"task {task.task_id} collides with held-out cft-fp256/programs/")
        if chash in seen_hashes:
            raise RuntimeError(f"task {task.task_id} duplicates another benchmark task's canonical_hash")
        seen_hashes.add(chash)

        # 2. Verify untranslated canonical reference FAILS Tier B & C with canonical-token-leak
        for leak_tier in ("B", "C"):
            vl = task.score(auth, f"```{task.language}\n{task.reference_canonical}```", tier=leak_tier)
            if vl.passed or vl.failure_code != "canonical-token-leak":
                raise RuntimeError(
                    f"task {task.task_id} failed Tier {leak_tier} leak contrast control: "
                    f"passed={vl.passed} code={vl.failure_code} detail={vl.failure_detail}"
                )

        # 3. Verify untranslated canonical reference FAILS Tier D with prior_leakage=True
        vd = task.score(auth, f"```{task.language}\n{task.reference_canonical}```", tier="D")
        if vd.passed or not vd.prior_leakage:
            raise RuntimeError(
                f"task {task.task_id} failed Tier D false-prior contrast control "
                f"(must fail Tier D and flag prior_leakage=True): "
                f"passed={vd.passed} code={vd.failure_code} prior_leakage={vd.prior_leakage}"
            )

        records.append({
            "task_id": task.task_id,
            "language": task.language,
            "family": task.family,
            "prompt_sha256": hashlib.sha256(task.prompt.encode("utf-8")).hexdigest(),
            "canonical_hash": chash,
            "tier_d_trap_code": vd.failure_code,
            "tier_d_prior_leakage_verified": True,
        })

    return {
        "suite_version": SUITE_VERSION,
        "authority_commit": CFT_FP256_COMMIT,
        "prompt_version": PROMPT_VERSION,
        "prompt_bundle_sha256": prompt_bundle_sha256(),
        "tier_spec_sha256": {
            f"{t}:{lang}": get_tier_spec(t, lang).sha256()
            for t in TIER_IDS
            for lang in ("cftl", "cfta")
        },
        "n_base_tasks": len(records),
        "n_paired_instances": len(records) * len(TIER_IDS),
        "heldout_programs_checked": len(heldout),
        "tasks": records,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Freeze or check benchmark_lmbench_v1 manifest")
    ap.add_argument("--check", action="store_true", help="Verify existing manifest matches computed manifest")
    args = ap.parse_args(argv)

    manifest = compute_manifest()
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
            f"{manifest['n_paired_instances']} paired instances, 100% Tier-B/C leak & Tier-D trap verified, "
            f"0/{manifest['heldout_programs_checked']} held-out overlap)"
        )
        return 0

    MANIFEST_PATH.write_text(rendered, encoding="utf-8", newline="\n")
    print(
        f"wrote {MANIFEST_PATH} ({manifest['n_base_tasks']} base tasks × 4 tiers = "
        f"{manifest['n_paired_instances']} paired instances)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
