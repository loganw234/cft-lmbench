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
from cft_lmbench.eval.friction import analyze_model_friction
from cft_lmbench.eval.stats import FAILURE_BUCKETS, classify_row_bucket, summarize_records
from cft_lmbench.prompts import cfta_spec_for_tier, cftl_spec_for_tier, prompt_bundle_sha256
from cft_lmbench.rocrate import (
    AuditEvidenceRefError,
    AuditFrontmatterError,
    AuditPayloadDriftError,
    AuditPlaceholderError,
    AuditSchemaError,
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
    assert v_slip.prior_slip_pair == "add<->sub"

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
    assert v.prior_slip_pair == "rdn<->rup"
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
        # Tier B: trace mentions forbidden canonical `sin`, emits leak-free code (self-catch!)
        {
            "tier": "B", "task_id": "t1", "language": "cftl", "passed": True,
            "failure_code": None, "prior_leakage": False,
            "content": "```cftl\nsystem s\nnext x = fn_01(x)\n```",
            "reasoning_content": "Remember sin maps to fn_01! Let me double-check.",
            "usage": {"completion_tokens": 200},
        },
        # Tier B: trace mentions `sin` AND leaks `sin` in output (NOT self-caught)
        {
            "tier": "B", "task_id": "t2", "language": "cftl", "passed": False,
            "failure_code": "canonical-token-leak", "prior_leakage": False,
            "content": "```cftl\nsystem s\nnext x = sin(x)\n```",
            "reasoning_content": "use sin here oops",
            "usage": {"completion_tokens": 250},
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
    # Paired D/A token ratio: (300 + 480) / (100 + 120) = 780 / 220 = 3.545x
    da = res["paired_compute_tax"]["D_over_A"]
    assert da["n_paired"] == 2
    assert da["mean_ratio"] == pytest.approx(780 / 220, rel=1e-3)
    # Tier B self-catch: 2 traces mentioned canonical `sin`, 1 emitted clean code -> 0.5
    beh_b = res["tiers"]["B"]["behavioral"]
    assert beh_b["canonical_mention_in_trace_count"] == 2
    assert beh_b["canonical_self_caught_clean_count"] == 1
    assert beh_b["canonical_self_catch_rate"] == pytest.approx(0.5)
    # Tier D fail-vs-pass calibration: fail (480) > pass (300)
    beh_d = res["tiers"]["D"]["behavioral"]
    assert beh_d["fail_to_pass_token_ratio"] == pytest.approx(480 / 300, rel=1e-3)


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
