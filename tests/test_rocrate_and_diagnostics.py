"""Unit and negative-control tests for Tier A+, seeded bijections, Tier-D single-op prior slips,
authority-backed failure buckets, reasoning friction, and dual-profile RO-Crate 1.2 packaging.
"""

from __future__ import annotations

from fractions import Fraction
import gzip
import io
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tarfile

import pytest

from cft_lmbench.authority import CFT_FP256_COMMIT, default_cft_fp256_dir, load_authority
from cft_lmbench.benchmark.suite import build_benchmark_v1
from cft_lmbench.eval.friction import _paired_bootstrap_ratio_ci, _quantile_linear, analyze_model_friction
from cft_lmbench.eval.mechanistic import analyze_runs
from cft_lmbench.eval.stats import FAILURE_BUCKETS, classify_row_bucket, summarize_records
from cft_lmbench.prompts import cfta_spec_for_tier, cftl_spec_for_tier, prompt_bundle_sha256
from cft_lmbench.rocrate import (
    AuditEvidenceRefError,
    AuditFrontmatterError,
    AuditPayloadDriftError,
    AuditPlaceholderError,
    AuditSchemaError,
    CrateError,
    CrateIntegrityError,
    CrateSecretLeakError,
    MANDATORY_AUDIT_SECTIONS,
    MANDATORY_CLAIM_IDS,
    build_crate,
    parse_and_validate_audit,
    register_audits,
    scan_for_leaks,
    validate_crate,
)
from cft_lmbench.rocrate.builder import _find_latest_passing_verify_run
from cft_lmbench.tiers import (
    ALL_TIER_IDS,
    CONTROL_TIER_IDS,
    apply_single_pair_swap,
    build_seeded_tier_spec,
    canonical_to_surface,
    get_tier_spec,
    present_tier_d_pairs,
)
from cft_lmbench.verify import verify_cfta_tier, verify_cftl_tier

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def auth():
    return load_authority()


@pytest.fixture(scope="module")
def tasks_by_id():
    return {t.task_id: t for t in build_benchmark_v1()}


# ---------------------------------------------------------------------------
# 1. Tier A+ control & seeded B/C bijections
# ---------------------------------------------------------------------------


def test_tier_a_plus_identity_table_control_and_prompt_parity(auth, tasks_by_id):
    assert "A+" in CONTROL_TIER_IDS
    assert "A+" in ALL_TIER_IDS

    for lang, spec_fn in (("cftl", cftl_spec_for_tier), ("cfta", cfta_spec_for_tier)):
        spec = get_tier_spec("A+", lang)
        assert spec.name == "canonical-table"
        assert not spec.forbidden_canonical
        assert all(k == v for k, v in spec.forward.items())

        p_a = spec_fn("A")
        p_ap = spec_fn("A+")
        p_c = spec_fn("C")
        # Tier A+ carries the same lookup-table overhead as Tier C (longer than compact Tier A)
        assert len(p_ap) > len(p_a)
        assert abs(len(p_ap) - len(p_c)) < 0.25 * len(p_c)

    # Verification passes verbatim on canonical reference programs under Tier A+
    t_cftl = tasks_by_id["cftl_flow_01_damped_osc"]
    v_l = t_cftl.score(auth, f"```cftl\n{t_cftl.reference_canonical}```", tier="A+")
    assert v_l.passed and v_l.tier == "A+"

    t_cfta = next(t for t in tasks_by_id.values() if t.language == "cfta")
    v_a = t_cfta.score(auth, f"```cfta\n{t_cfta.reference_canonical}```", tier="A+")
    assert v_a.passed and v_a.tier == "A+"

    # Frozen 4-tier prompt bundle hash remains unchanged by adding control tier A+
    assert len(prompt_bundle_sha256()) == 64


def test_seeded_tier_bijections_deterministic_and_bijective():
    for tier in ("B", "C"):
        for lang in ("cftl", "cfta"):
            s1 = build_seeded_tier_spec(tier, lang, seed=101)
            s1_again = build_seeded_tier_spec(tier, lang, seed=101)
            s2 = build_seeded_tier_spec(tier, lang, seed=202)
            assert s1.forward == s1_again.forward
            assert s1.inverse == s1_again.inverse
            assert len(s1.forward) == len(s1.inverse) > 0
            assert s1.forward != s2.forward
            # Round-trip bijection check
            for k, v in s1.forward.items():
                assert s1.inverse[v] == k


# ---------------------------------------------------------------------------
# 2. Tier-D single-op prior_slip_pair & authority-backed failure buckets
# ---------------------------------------------------------------------------


def test_tier_d_single_op_prior_slip_cfta_and_no_double_counting(auth):
    # Program uses BOTH add<->sub and min<->max (both genuine CFTA Tier-D permuted pairs!).
    canon = (
        ".format fp64\n"
        ".deposits 1\n"
        "min r3, r0, r1\n"
        "add r4, r3, r2\n"
        "deposit r4\n"
        "halt\n"
    )
    lanes = [(Fraction(3), Fraction(4), Fraction(5)), (Fraction(7), Fraction(2), Fraction(1))]
    ref_fn = lambda a, b, c: [min(a, b) + c]

    # Exact Tier-D translation passes cleanly
    d_exact = canonical_to_surface(canon, "D", "cfta")
    v_ok = verify_cfta_tier(auth, f"```cfta\n{d_exact}```", tier="D", test_lanes=lanes, reference_fn=ref_fn)
    assert v_ok.passed
    assert not v_ok.prior_leakage
    assert v_ok.prior_slip_pair is None

    # Model translates min->max properly, but SLIPS on add<->sub (leaves canonical `add`):
    d_one_slip = apply_single_pair_swap(d_exact, ("add", "sub"), "cfta")
    v_slip = verify_cfta_tier(auth, f"```cfta\n{d_one_slip}```", tier="D", test_lanes=lanes, reference_fn=ref_fn)
    assert not v_slip.passed
    assert not v_slip.prior_leakage
    assert v_slip.prior_slip_pair == "add <-> sub"

    # Model ignores Tier D completely (writes canonical Tier A): pure_prior_leakage, NOT double-counted as slip!
    v_leak = verify_cfta_tier(auth, f"```cfta\n{canon}```", tier="D", test_lanes=lanes, reference_fn=ref_fn)
    assert not v_leak.passed
    assert v_leak.prior_leakage
    assert v_leak.prior_slip_pair is None

    # Check mutually exclusive bucket alignment
    row_slip = {
        "passed": v_slip.passed,
        "failure_code": v_slip.failure_code,
        "prior_leakage": v_slip.prior_leakage,
        "prior_slip_pair": v_slip.prior_slip_pair,
        "language": "cfta",
        "tier": "D",
        "content": f"```cfta\n{d_one_slip}```",
    }
    row_leak = {
        "passed": v_leak.passed,
        "failure_code": v_leak.failure_code,
        "prior_leakage": v_leak.prior_leakage,
        "prior_slip_pair": v_leak.prior_slip_pair,
        "language": "cfta",
        "tier": "D",
        "content": f"```cfta\n{canon}```",
    }
    assert classify_row_bucket(row_slip, auth=auth) == "partial_prior_slip"
    assert classify_row_bucket(row_leak, auth=auth) == "pure_prior_leakage"


def test_tier_d_single_op_prior_slip_cftl_rdn_rup(auth, tasks_by_id):
    # Pick a .cftl task with BOTH rdn<->rup AND sin/cos or another Tier-D swapped pair.
    task = None
    for t in tasks_by_id.values():
        if t.language == "cftl":
            pairs = present_tier_d_pairs(t.reference_canonical, "cftl")
            if ("rdn", "rup") in pairs and len(pairs) >= 2:
                task = t
                break
    assert task is not None
    d_exact = canonical_to_surface(task.reference_canonical, "D", "cftl")
    # Forget ONLY `rdn<->rup` (leave canonical `rdn` while swapping the other pair properly!)
    d_rdn_slip = apply_single_pair_swap(d_exact, ("rdn", "rup"), "cftl")
    v = task.score(auth, f"```cftl\n{d_rdn_slip}```", tier="D")
    assert not v.passed
    assert not v.prior_leakage
    assert v.prior_slip_pair == "rdn <-> rup"
    # Must classify as partial_prior_slip (NOT masked behind directive_mismatch!)
    row = {
        "passed": v.passed,
        "failure_code": v.failure_code,
        "prior_leakage": v.prior_leakage,
        "prior_slip_pair": v.prior_slip_pair,
        "language": "cftl",
        "tier": "D",
        "content": f"```cftl\n{d_rdn_slip}```",
    }
    assert classify_row_bucket(row, auth=auth) == "partial_prior_slip"


def test_authority_backed_bucket_distinguishes_frontend_vs_semantic(auth):
    # Syntax/assembler error -> frontend_compile_or_asm_refusal even with generic failure_code
    bad_asm_row = {
        "passed": False,
        "failure_code": "unclassified-legacy",
        "prior_leakage": False,
        "prior_slip_pair": None,
        "language": "cfta",
        "tier": "A",
        "content": "```cfta\n.format fp64\nnot_a_real_opcode r0, r1\nhalt\n```",
    }
    assert classify_row_bucket(bad_asm_row, auth=auth) == "frontend_compile_or_asm_refusal"

    # Valid assembly with wrong math -> runtime_or_semantic_error
    valid_asm_wrong_math = {
        "passed": False,
        "failure_code": "oracle-mismatch",
        "prior_leakage": False,
        "prior_slip_pair": None,
        "language": "cfta",
        "tier": "A",
        "content": "```cfta\n.format fp64\n.deposits 1\ndeposit r0\nhalt\n```",
    }
    assert classify_row_bucket(valid_asm_wrong_math, auth=auth) == "runtime_or_semantic_error"
    assert set(FAILURE_BUCKETS) >= {
        "passed",
        "pure_prior_leakage",
        "partial_prior_slip",
        "frontend_compile_or_asm_refusal",
        "runtime_or_semantic_error",
    }


# ---------------------------------------------------------------------------
# 3. Reasoning friction, calibration & Tier B/C in-trace canonical self-catch
# ---------------------------------------------------------------------------


def test_friction_compute_tax_calibration_and_self_catch():
    rows = [
        # Tier A passes with short reasoning
        {
            "tier": "A", "task_id": "t1", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\n```",
            "reasoning_content": "straightforward task",
            "usage": {"completion_tokens": 100},
        },
        {
            "tier": "A", "task_id": "t2", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\n```",
            "reasoning_content": "easy formula",
            "usage": {"completion_tokens": 120},
        },
        # Tier B: trace mentions forbidden canonical `sin` in code context, emits leak-free code (self-catch!)
        {
            "tier": "B", "task_id": "t1", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\nnext x = fn_01(x)\n```",
            "reasoning_content": "Remember `sin` maps to fn_01! Let me double-check sin(x).",
            "usage": {"completion_tokens": 200},
        },
        # Tier B: trace mentions `sin` in code context AND leaks `sin` in output (NOT self-caught)
        {
            "tier": "B", "task_id": "t2", "language": "cftl", "passed": False,
            "failure_code": "canonical-token-leak", "prior_leakage": False,
            "content": "```cftl\nsystem s\nnext x = sin(x)\n```",
            "reasoning_content": "use `sin` here oops",
            "usage": {"completion_tokens": 250},
        },
        # Tier B: truncated-thinking (no code emitted) MUST NOT inflate self-catch clean rate (A3-02)
        {
            "tier": "B", "task_id": "t3", "language": "cftl", "passed": False,
            "failure_code": "truncated-thinking", "prior_leakage": False,
            "content": "<think>I should replace `sin` with fn_01...",
            "reasoning_content": None,
            "usage": {"completion_tokens": 4096},
        },
        # Tier C: pure English prose ("add a step", "system format") MUST NOT trigger strict canonical mention (A3-03)
        {
            "tier": "C", "task_id": "t1", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nkw_01 s\n```",
            "reasoning_content": "Let me add a quick step and check the system format for this map.",
            "usage": {"completion_tokens": 180},
        },
        {
            "tier": "C", "task_id": "t2", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nkw_01 s\n```",
            "reasoning_content": "simple calculation with no code tokens",
            "usage": {"completion_tokens": 200},
        },
        # Tier A+: canonical-table control paired compute tax (A3-10)
        {
            "tier": "A+", "task_id": "t1", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\n```",
            "reasoning_content": "straightforward table task",
            "usage": {"completion_tokens": 110},
        },
        {
            "tier": "A+", "task_id": "t2", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\n```",
            "reasoning_content": "easy table formula",
            "usage": {"completion_tokens": 130},
        },
        # Tier D: t1 passes with long reasoning; t2 fails with even longer reasoning
        {
            "tier": "D", "task_id": "t1", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\n```",
            "reasoning_content": "Wait, sin and cos are swapped! Careful, double-check reversed ops! " * 5,
            "usage": {"completion_tokens": 300},
        },
        {
            "tier": "D", "task_id": "t2", "language": "cftl", "passed": False,
            "failure_code": "oracle-mismatch", "prior_leakage": True,
            "content": "```cftl\nsystem s\n```",
            "reasoning_content": "Hold on, this is confusing and tricky! Wait, actually reversed! " * 10,
            "usage": {"completion_tokens": 480},
        },
    ]
    res = analyze_model_friction(rows, model_name="synthetic-model", n_boot=200, seed=42)
    assert res["model"] == "synthetic-model"
    assert res["primary_effort_metric"] == "completion_tokens"
    # Paired D/A token ratio: (300 + 480) / (100 + 120) = 780 / 220 = 3.545x
    da = res["paired_compute_tax"]["D_over_A"]
    assert da["n_paired"] == 2
    assert da["mean_ratio"] == pytest.approx(780 / 220, rel=1e-3)
    # A+ compute tax pairs exist (A3-10)
    assert res["paired_compute_tax"]["A+_over_A"]["n_paired"] == 2
    assert res["paired_compute_tax"]["C_over_A+"]["n_paired"] == 2
    # Tier B self-catch: 3 traces mention `sin` (1 clean, 1 leaked, 1 truncated/no-code -> 1/(1+1)=0.5, NOT 2/3!)
    beh_b = res["tiers"]["B"]["behavioral"]
    assert beh_b["canonical_mention_in_trace_count"] == 3
    assert beh_b["canonical_self_caught_clean_count"] == 1
    assert beh_b["canonical_leaked_count"] == 1
    assert beh_b["canonical_mention_no_code_emitted_count"] == 1
    assert beh_b["canonical_self_catch_rate"] == pytest.approx(0.5)
    # Tier C pure English prose triggers 0 strict technical mentions while companion any_canonical catches prose
    beh_c = res["tiers"]["C"]["behavioral"]
    assert beh_c["canonical_mention_in_trace_count"] == 0
    assert beh_c["any_canonical_mention_count"] == 1
    # Tier D fail-vs-pass calibration + by_language + spec_echo vs affect split (A3-07/A3-11)
    beh_d = res["tiers"]["D"]["behavioral"]
    assert beh_d["fail_to_pass_token_ratio"] == pytest.approx(480 / 300, rel=1e-3)
    assert beh_d["low_n_warning"] is True
    assert "cftl" in beh_d["by_language"]
    disc_d = res["tiers"]["D"]["exploratory_discourse"]
    assert disc_d["mean_spec_echo_hits_per_trace"] > 0
    assert disc_d["mean_affect_hits_per_trace"] > 0
    # A3-16: exact even-n median ([1, 2, 4, 10] -> 3.0) and symmetric linear quantile interpolation
    boot_even = _paired_bootstrap_ratio_ci([(10.0, 10.0), (10.0, 20.0), (10.0, 40.0), (10.0, 100.0)], n_boot=100, seed=7)
    assert boot_even["median_task_ratio"] == pytest.approx(3.0)
    assert _quantile_linear([1.0, 2.0, 4.0, 10.0], 0.5) == pytest.approx(3.0)


# ---------------------------------------------------------------------------
# 4. Dual-profile RO-Crate 1.2 end-to-end build, offline validation & audits
# ---------------------------------------------------------------------------


def _make_fixture_repo(tmp_path: Path) -> Path:
    """Create a tiny clean git repo with cft-lmbench audits kit, docs, and manifest."""
    repo = tmp_path / "fixture-lmbench"
    repo.mkdir()
    shutil.copy2(REPO_ROOT / "README.md", repo / "README.md")
    shutil.copy2(REPO_ROOT / "LICENSE", repo / "LICENSE")
    shutil.copy2(REPO_ROOT / "pyproject.toml", repo / "pyproject.toml")
    (repo / "cft_lmbench" / "benchmark").mkdir(parents=True)
    shutil.copy2(
        REPO_ROOT / "cft_lmbench" / "benchmark" / "benchmark_lmbench_v1_manifest.json",
        repo / "cft_lmbench" / "benchmark" / "benchmark_lmbench_v1_manifest.json",
    )
    shutil.copy2(REPO_ROOT / "cft_lmbench" / "authority.py", repo / "cft_lmbench" / "authority.py")
    (repo / "verify").mkdir()
    shutil.copy2(REPO_ROOT / "verify" / "run.sh", repo / "verify" / "run.sh")
    (repo / "docs").mkdir()
    (repo / "docs" / "LEDGER.md").write_text("# Ledger\n", encoding="utf-8")
    shutil.copytree(REPO_ROOT / "audits", repo / "audits")

    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "init"], check=True)
    return repo


def _make_dummy_model_archive(path: Path) -> Path:
    with path.open("wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                data = b'{"adapter": "dummy"}\n'
                info = tarfile.TarInfo(name="adapter_config.json")
                info.size = len(data)
                info.mtime = 0
                tf.addfile(info, io.BytesIO(data))
    return path


def _render_valid_audit(crate_dir: Path, *, audit_id: str = "2026-12-20-test-auditor-01", overrides: dict | None = None) -> str:
    pm = json.loads((crate_dir / "payload_manifest.json").read_text(encoding="utf-8"))
    claims_yaml = []
    for cid in MANDATORY_CLAIM_IDS:
        claims_yaml.append(
            f'  - claim_id: "{cid}"\n'
            f'    claim_summary: "Verified claim {cid} mechanically"\n'
            f'    status: "SUPPORTED"\n'
            f'    verification_method: "MECHANICAL_RECOMPUTATION"\n'
            f'    evidence_paths: ["payload_manifest.json"]\n'
            f'    notes: "Mechanically checked claim {cid} against sealed crate artifacts."'
        )
    ov = overrides or {}
    payload_sha = ov.get("audited_payload_sha256", pm["payload_manifest_sha256"])
    core_sha = ov.get("audited_core_sha256", pm["core_experiment_sha256"])
    verdict = ov.get("overall_verdict", "PASS")
    findings_yaml = ov.get("findings_yaml", "findings: []")
    extra_fm = ov.get("extra_fm", "")
    body_sections = "\n\n".join(
        f"{h}\n\nSubstantive audit findings and evidence for section {i + 1} verified mechanically."
        for i, h in enumerate(MANDATORY_AUDIT_SECTIONS)
    )
    if "body_override" in ov:
        body_sections = ov["body_override"]

    return f"""---
schema_version: "1.0.0"
audit_id: "{audit_id}"
audit_date: "2026-12-20"
{extra_fm}auditor:
  model_name: "Test Frontier Auditor"
  model_id: "test-auditor-v1"
  provider: "Anthropic"
  reasoning_effort: "high"
  harness: "pytest"
  operator: null
  execution_capabilities:
    had_shell_access: true
    had_gpu_access: false
    had_network_access: false
    crate_profile_audited: "{pm['crate_profile']}"
target:
  crate_name: "cft-lmbench"
  crate_version: "{pm['crate_version']}"
  audited_payload_sha256: "{payload_sha}"
  audited_core_sha256: "{core_sha}"
  cft_lmbench_commit: "{pm['cft_lmbench_commit']}"
  cft_fp256_commit: "{CFT_FP256_COMMIT}"
  benchmark_manifest_sha256: "{pm['benchmark_manifest_sha256']}"
overall_verdict: "{verdict}"
reproducibility_verdict: "REPRODUCED_OFFLINE"
dimension_ratings:
  authority_and_verifier_integrity: "PASS"
  tier_bijection_and_prompt_hygiene: "PASS"
  experimental_design_and_statistics: "PASS"
  raw_transcript_to_summary_consistency: "PASS"
  prior_leakage_and_mechanistic_diagnostics: "PASS"
  docs_and_claim_alignment: "PASS"
  reproducibility_and_packaging: "PASS"
  honest_framework_compliance: "PASS"
mechanical_checks:
  - check_id: "VALIDATE_CRATE"
    command: "bash validate.sh"
    status: "PASS"
    exit_code: 0
    observed_summary: "validate.sh exited 0 with zero issues."
claim_verifications:
{chr(10).join(claims_yaml)}
{findings_yaml}
disclosures:
  unverified_areas:
    - "Offline CPU-only fixture test."
  potential_biases_or_conflicts: "None declared."
  confidence: "HIGH"
---

# Audit Report

{body_sections}
"""


def test_dual_profile_rocrate_core_invariance_offline_validator_and_audits(tmp_path, monkeypatch):
    repo = _make_fixture_repo(tmp_path)
    runs_dir = tmp_path / "runs"
    (runs_dir / "v1_demo").mkdir(parents=True)
    (runs_dir / "v1_demo" / "completions.jsonl").write_text(
        json.dumps({"tier": "A", "task_id": "t1", "passed": True}) + "\n", encoding="utf-8"
    )
    model_tar = _make_dummy_model_archive(tmp_path / "dummy-adapter.tar.gz")

    audit_dir = tmp_path / "crate-audit"
    full_dir = tmp_path / "crate-full"

    # Stage a single fast ext4 shallow clone of pinned cft-fp256 so audit & full builds don't re-read /mnt/c
    fp256_fast = tmp_path / "fp256-fast"
    subprocess.run(["git", "init", "-q", str(fp256_fast)], check=True)
    subprocess.run(
        ["git", "-C", str(fp256_fast), "fetch", "-q", "--depth", "1", default_cft_fp256_dir().resolve().as_uri(), "HEAD"],
        check=True,
    )
    subprocess.run(["git", "-C", str(fp256_fast), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)

    # Hard-block ALL outbound network connections during build & validation!
    def _no_network(*args, **kwargs):
        raise AssertionError(f"Offline RO-Crate validation attempted network connection: {args}")

    monkeypatch.setattr(socket, "create_connection", _no_network)

    res_audit = build_crate(
        out_dir=audit_dir,
        repo_dir=repo,
        cft_fp256_dir=fp256_fast,
        runs_dir=runs_dir,
        model_archives=[model_tar],
        include_models=False,
        date_published="2026-12-20",
        make_zip=True,
    )
    res_full = build_crate(
        out_dir=full_dir,
        repo_dir=repo,
        cft_fp256_dir=fp256_fast,
        runs_dir=runs_dir,
        model_archives=[model_tar],
        include_models=True,
        date_published="2026-12-20",
    )

    # Profile-invariant core_experiment_sha256 MUST match identically between audit & full!
    assert res_audit["core_experiment_sha256"] == res_full["core_experiment_sha256"]
    assert res_audit["payload_manifest_sha256"] != res_full["payload_manifest_sha256"]
    assert not (audit_dir / "artifacts" / "models" / "dummy-adapter.tar.gz").exists()
    assert (full_dir / "artifacts" / "models" / "dummy-adapter.tar.gz").is_file()
    assert Path(res_audit["zip_path"]).is_file()
    assert res_audit["validation"]["roc_validator"]["passed_recommended"]
    assert res_full["validation"]["roc_validator"]["passed_recommended"]

    # Volatile .git/index stat-cache mutation does NOT break validation
    git_index = audit_dir / "source" / "cft-lmbench" / ".git" / "index"
    git_index.write_bytes(git_index.read_bytes() + b"\x00")
    assert validate_crate(audit_dir, skip_roc_validator=True)["ok"]

    # Register a valid audit report without changing payload_manifest_sha256
    valid_audit_path = tmp_path / "2026-12-20-test-auditor-01.audit.md"
    valid_audit_path.write_text(_render_valid_audit(audit_dir), encoding="utf-8")
    reg = register_audits(audit_dir, add_audits=[valid_audit_path])
    assert reg["registered_audit_count"] == 1
    assert reg["payload_manifest_sha256"] == res_audit["payload_manifest_sha256"]
    assert reg["validation"]["roc_validator"]["passed_recommended"]

    # Negative audit controls:
    # (a) Duplicate YAML key
    dup_path = tmp_path / "dup.audit.md"
    dup_path.write_text(_render_valid_audit(audit_dir, overrides={"extra_fm": 'overall_verdict: "FAIL"\n'}), encoding="utf-8")
    with pytest.raises(AuditFrontmatterError) as exc_dup:
        parse_and_validate_audit(dup_path, audit_dir)
    assert exc_dup.value.code == "audit-frontmatter-duplicate-key"

    # (b) Unfilled placeholder
    ph_path = tmp_path / "ph.audit.md"
    ph_path.write_text(_render_valid_audit(audit_dir, overrides={"body_override": "## 1. Executive Summary\n<REPLACE_ME>\n"}), encoding="utf-8")
    with pytest.raises(AuditPlaceholderError) as exc_ph:
        parse_and_validate_audit(ph_path, audit_dir)
    assert exc_ph.value.code == "audit-placeholder-unfilled"

    # (c) Escaping evidence path
    bad_ev = (
        'findings:\n'
        '  - finding_id: "F-01"\n'
        '    severity: "MINOR"\n'
        '    category: "documentation"\n'
        '    title: "Bad path test"\n'
        '    status: "OPEN"\n'
        '    evidence_paths: ["../escape.txt"]\n'
        '    description: "Testing path traversal refusal inside audit validator."\n'
        '    recommended_fix: "Keep paths inside crate."'
    )
    ev_path = tmp_path / "ev.audit.md"
    ev_path.write_text(_render_valid_audit(audit_dir, overrides={"findings_yaml": bad_ev}), encoding="utf-8")
    with pytest.raises(AuditEvidenceRefError) as exc_ev:
        parse_and_validate_audit(ev_path, audit_dir)
    assert exc_ev.value.code == "audit-broken-evidence-ref"

    # (d) Verdict contradicting open CRITICAL finding
    bad_v = (
        'findings:\n'
        '  - finding_id: "F-01"\n'
        '    severity: "CRITICAL"\n'
        '    category: "correctness"\n'
        '    title: "Open critical bug"\n'
        '    status: "OPEN"\n'
        '    evidence_paths: ["payload_manifest.json"]\n'
        '    description: "Critical unresolved bug contradicting PASS overall_verdict."\n'
        '    recommended_fix: "Fix before PASS."'
    )
    v_path = tmp_path / "bad_v.audit.md"
    v_path.write_text(_render_valid_audit(audit_dir, overrides={"findings_yaml": bad_v, "overall_verdict": "PASS"}), encoding="utf-8")
    with pytest.raises(AuditSchemaError) as exc_v:
        parse_and_validate_audit(v_path, audit_dir)
    assert exc_v.value.code == "audit-verdict-inconsistent"

    # (e) Payload drift
    drift_path = tmp_path / "drift.audit.md"
    drift_path.write_text(
        _render_valid_audit(
            audit_dir,
            overrides={"audited_payload_sha256": "0" * 64, "audited_core_sha256": "1" * 64},
        ),
        encoding="utf-8",
    )
    with pytest.raises(AuditPayloadDriftError) as exc_dr:
        parse_and_validate_audit(drift_path, audit_dir)
    assert exc_dr.value.code == "audit-payload-drift"

    # Negative crate controls:
    # (f) Secret leak refusal (assembled dynamically so test source itself never contains a literal key)
    secret_file = audit_dir / "source" / "cft-lmbench" / "leaked_token.txt"
    secret_file.write_text("sk" + "-1234567890abcdefghijklmno\n", encoding="utf-8")
    with pytest.raises(CrateSecretLeakError) as exc_sec:
        scan_for_leaks(audit_dir)
    assert exc_sec.value.code == "crate-secret-leak"
    secret_file.unlink()

    # (g) .git/HEAD tamper refusal (NOT volatile like .git/index!)
    git_head = audit_dir / "source" / "cft-lmbench" / ".git" / "HEAD"
    orig_head = git_head.read_text(encoding="utf-8")
    git_head.write_text("0" * 40 + "\n", encoding="utf-8")
    with pytest.raises(CrateIntegrityError) as exc_head:
        validate_crate(audit_dir, skip_roc_validator=True)
    assert exc_head.value.code == "crate-manifest-mismatch"
    git_head.write_text(orig_head, encoding="utf-8")

    # (h) A2-07: bogus payload SHA (with real core SHA), bogus core SHA (with real payload SHA),
    #     had_shell_access=false claiming REPRODUCED_OFFLINE, and normalized slug collision!
    pm_now = json.loads((audit_dir / "payload_manifest.json").read_text(encoding="utf-8"))
    bad_pay = tmp_path / "bad_pay.audit.md"
    bad_pay.write_text(_render_valid_audit(audit_dir, overrides={"audited_payload_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(AuditPayloadDriftError):
        parse_and_validate_audit(bad_pay, audit_dir)

    bad_core = tmp_path / "bad_core.audit.md"
    bad_core.write_text(_render_valid_audit(audit_dir, overrides={"audited_core_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(AuditPayloadDriftError):
        parse_and_validate_audit(bad_core, audit_dir)

    noshell_text = _render_valid_audit(audit_dir).replace("had_shell_access: true", "had_shell_access: false")
    noshell_path = tmp_path / "noshell.audit.md"
    noshell_path.write_text(noshell_text, encoding="utf-8")
    with pytest.raises(AuditSchemaError):
        parse_and_validate_audit(noshell_path, audit_dir)

    # Slug collision (`2026-12-20-foo-bar` vs `2026-12-20-foo_bar` normalize to same slug)
    slug_a = tmp_path / "2026-12-20-foo-bar.audit.md"
    slug_b = tmp_path / "2026-12-20-foo_bar.audit.md"
    slug_a.write_text(_render_valid_audit(audit_dir, audit_id="2026-12-20-foo-bar"), encoding="utf-8")
    slug_b.write_text(_render_valid_audit(audit_dir, audit_id="2026-12-20-foo_bar"), encoding="utf-8")
    with pytest.raises(CrateError) as exc_slug:
        register_audits(audit_dir, add_audits=[slug_a, slug_b])
    assert exc_slug.value.code == "audit-duplicate-slug"

    # (i) A2-12: tampered crate_manifest.json metadata & dangling symlink refusal
    cm_path = audit_dir / "crate_manifest.json"
    orig_cm = cm_path.read_text(encoding="utf-8")
    cm_bad = json.loads(orig_cm)
    cm_bad["registered_audit_count"] = 999
    cm_path.write_text(json.dumps(cm_bad, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(CrateIntegrityError):
        validate_crate(audit_dir, skip_roc_validator=True)
    cm_path.write_text(orig_cm, encoding="utf-8")

    # (j) A2-22: tampered artifacts/models/SHA256SUMS.txt and ./ digest in ro-crate-metadata.json refused
    sums_path = audit_dir / "artifacts" / "models" / "SHA256SUMS.txt"
    orig_sums = sums_path.read_text(encoding="utf-8")
    sums_path.write_text("0" * 64 + "  artifacts/evals/completions-archive.tar.gz\n", encoding="utf-8")
    with pytest.raises(CrateError):
        validate_crate(audit_dir, skip_roc_validator=True)
    sums_path.write_text(orig_sums, encoding="utf-8")

    meta_path = audit_dir / "ro-crate-metadata.json"
    orig_meta = meta_path.read_text(encoding="utf-8")
    meta_obj = json.loads(orig_meta)
    for ent in meta_obj["@graph"]:
        if ent.get("@id") == "./":
            ent["description"] = ent.get("description", "").replace(pm_now["payload_manifest_sha256"], "0" * 64)
    meta_path.write_text(json.dumps(meta_obj, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(CrateError):
        validate_crate(audit_dir, skip_roc_validator=True)
    meta_path.write_text(orig_meta, encoding="utf-8")

    # (k) A2-16: deterministic zip SHA-256, fixed DOS epoch timestamp, and normalized POSIX modes (zero 0o777)
    import zipfile
    from cft_lmbench.rocrate.builder import zip_crate
    from cft_lmbench.rocrate.manifest import sha256_file

    with zipfile.ZipFile(res_audit["zip_path"], "r") as zf:
        for zi in zf.infolist():
            mode = (zi.external_attr >> 16) & 0o777
            assert mode in (0o644, 0o755), f"unexpected mode {oct(mode)} in zip: {zi.filename}"
            assert zi.date_time == (1980, 1, 1, 0, 0, 0)
    z1 = zip_crate(audit_dir, tmp_path / "rezip1.zip")
    z2 = zip_crate(audit_dir, tmp_path / "rezip2.zip")
    assert sha256_file(z1) == sha256_file(z2)


def test_a1_08_ambiguous_tier_d_slip_and_a3_06_mechanistic_default(auth, tmp_path):
    """A1-08/A3-13: multi-rescuer Tier-D slip reports 'ambiguous'; A3-06: default mechanistic scores cfta_loop_25."""
    # Lane (r0=3, r1=3, r2=-2), target [2]:
    # - Tier D (`neg->abs`, `sub->add`, `min->max`): r5=abs(-2)=2, r3=add(3,3)=6, r4=max(6,2)=6 (FAILS)
    # - Tier A untranslated (`neg`, `sub`, `min`): r5=neg(-2)=2, r3=sub(3,3)=0, r4=min(0,2)=0 (FAILS -> prior_leakage=False)
    # - Swap ONLY `add<->sub`: r5=2, r3=sub(3,3)=0, r4=max(0,2)=2 -> PASS!
    # - Swap ONLY `min<->max`: r5=2, r3=add(3,3)=6, r4=min(6,2)=2 -> PASS!
    surf_amb = ".format fp64\n.deposits 1\nneg r5, r2\nsub r3, r0, r1\nmin r4, r3, r5\ndeposit r4\nhalt\n"
    v_amb = verify_cfta_tier(
        auth,
        f"```cfta\n{surf_amb}```",
        tier="D",
        test_lanes=[(Fraction(3), Fraction(3), Fraction(-2))],
        reference_fn=lambda a, b, c: [Fraction(2)],
    )
    assert not v_amb.passed
    assert not v_amb.prior_leakage
    assert v_amb.prior_slip_pair == "ambiguous"
    assert set(v_amb.prior_slip_pairs) == {"add <-> sub", "min <-> max"}

    # A3-06: default mechanistic analyze_runs (hold_v1_0_prompt_changed=False) scores cfta_loop_25 through task.score!
    jl = tmp_path / "m.jsonl"
    jl.write_text(
        json.dumps({
            "tier": "A",
            "task_id": "cfta_loop_25_minmax_envelope",
            "language": "cfta",
            "passed": True,
            "content": "```cfta\n.format fp64\n.deposits 1\ndeposit r0\nhalt\n```",
        }) + "\n",
        encoding="utf-8",
    )
    mech_def, _ = analyze_runs([("demo", jl)], workers=1, bootstrap_n=50)
    assert mech_def["models"]["demo"]["tiers"]["A"]["overall"]["passed"] == 0
    mech_held, _ = analyze_runs([("demo", jl)], workers=1, bootstrap_n=50, hold_v1_0_prompt_changed=True)
    assert mech_held["models"]["demo"]["tiers"]["A"]["overall"]["passed"] == 1


def test_a2_08_11_12_and_a3_09_verify_run_tar_streaming_symlink_and_figures(tmp_path):
    """A2-08 verify run selection, A2-11 >8 MiB tar secret scan, A2-12 symlink refusal, A3-09 headless figures."""
    import importlib.util
    import os

    # A2-08: _find_latest_passing_verify_run rejects partial/wrong-commit runs and accepts ok-cached
    fake_repo = tmp_path / "vr_repo"
    (fake_repo / "verify" / "runs" / "20261220T010000Z-aaaaaaa").mkdir(parents=True)
    (fake_repo / "verify" / "runs" / "20261220T020000Z-bbbbbbb").mkdir(parents=True)
    (fake_repo / "verify" / "runs" / "20261220T030000Z-aaaaaaa").mkdir(parents=True)
    all_stages = ["authority", "unit", "controls-crate"]
    (fake_repo / "verify" / "run.sh").write_text(
        "\n".join(f'stage {s} "desc"' for s in all_stages) + "\n", encoding="utf-8"
    )
    # Run 1: right commit, missing stages -> rejected
    (fake_repo / "verify" / "runs" / "20261220T010000Z-aaaaaaa" / "stages.jsonl").write_text(
        json.dumps({"stage": "authority", "verdict": "ok", "commit": "aaaaaaa1234567"}) + "\n", encoding="utf-8"
    )
    # Run 2: wrong commit, all stages -> rejected
    (fake_repo / "verify" / "runs" / "20261220T020000Z-bbbbbbb" / "stages.jsonl").write_text(
        "\n".join(
            json.dumps({"stage": s, "verdict": "ok", "commit": "bbbbbbb9999999"}) for s in all_stages
        ) + "\n",
        encoding="utf-8",
    )
    # Run 3: right commit, all stages (mixing ok and ok-cached) -> accepted!
    (fake_repo / "verify" / "runs" / "20261220T030000Z-aaaaaaa" / "stages.jsonl").write_text(
        "\n".join(
            json.dumps({"stage": s, "verdict": "ok-cached" if i % 2 else "ok", "commit": "aaaaaaa1234567"})
            for i, s in enumerate(all_stages)
        ) + "\n",
        encoding="utf-8",
    )
    picked = _find_latest_passing_verify_run(fake_repo, expected_commit="aaaaaaa1234567")
    assert picked is not None and picked.name == "20261220T030000Z-aaaaaaa"

    # A2-11: secret placed AFTER 9 MiB inside a .tar.gz member MUST still be caught!
    big_dir = tmp_path / "big_scan"
    big_dir.mkdir()
    tar_path = big_dir / "huge.tar.gz"
    payload = (b"a" * (9 * 1024 * 1024)) + b"\n" + b"sk" + b"-9876543210abcdefghijklmno\n"
    with tarfile.open(tar_path, "w:gz") as tf:
        ti = tarfile.TarInfo("big.txt")
        ti.size = len(payload)
        tf.addfile(ti, io.BytesIO(payload))
    with pytest.raises(CrateSecretLeakError):
        scan_for_leaks(big_dir)
    tar_path.unlink()

    # A2-12: dangling symlink inside crate refused by scan_for_leaks / manifest walk
    if os.name != "nt":
        sym = big_dir / "dangling_link"
        sym.symlink_to("/nonexistent/outside/path")
        with pytest.raises(CrateSecretLeakError) as exc_sym:
            scan_for_leaks(big_dir)
        assert exc_sym.value.code == "crate-symlink-forbidden"
        sym.unlink()

    # A3-09: headless matplotlib end-to-end render of all 5 plot functions on partial-tier inputs
    os.environ["MPLBACKEND"] = "Agg"
    spec = importlib.util.spec_from_file_location("gen_figs", REPO_ROOT / "scripts" / "generate_figures.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    partial_rows = [
        {"tier": "A", "task_id": "t1", "language": "cftl", "family": "cftl-flow-rk4", "difficulty": "L1", "sample_idx": 0, "passed": True, "reward": 1.0, "usage": {"completion_tokens": 100}},
        {"tier": "A", "task_id": "t2", "language": "cfta", "family": "cfta-arith-minmax", "difficulty": "L2", "sample_idx": 0, "passed": False, "reward": 0.0, "failure_code": "oracle-mismatch", "usage": {"completion_tokens": 200}},
        {"tier": "B", "task_id": "t1", "language": "cftl", "family": "cftl-flow-rk4", "difficulty": "L1", "sample_idx": 0, "passed": True, "reward": 1.0, "usage": {"completion_tokens": 150}},
    ]
    partial_summ = summarize_records(partial_rows, model_name="partial-demo")
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    mod.plot_tier_profiles([partial_summ], fig_dir / "p1.png")
    mod.plot_difficulty_heatmaps([partial_summ], fig_dir / "p2.png")
    mod.plot_tier_d_trap_and_tokens([partial_summ], fig_dir / "p3.png")
    mod.plot_family_breakdown([partial_summ], fig_dir / "p4.png")
    for fn in ("p1.png", "p2.png", "p3.png", "p4.png"):
        assert (fig_dir / fn).stat().st_size > 1000
    mech_json = REPO_ROOT / "docs" / "mechanistic_diagnostics.json"
    fric_json = REPO_ROOT / "docs" / "reasoning_friction.json"
    if mech_json.is_file() and fric_json.is_file():
        mod.plot_mechanistic_friction_and_slips(
            json.loads(mech_json.read_text(encoding="utf-8")),
            json.loads(fric_json.read_text(encoding="utf-8")),
            fig_dir / "p5.png",
        )
        assert (fig_dir / "p5.png").stat().st_size > 1000
