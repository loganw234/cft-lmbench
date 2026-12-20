"""Permanent mechanical doc-vs-code-vs-artifact consistency gate (Auditor 4 safeguard).

Prevents drift across README.md, AGENTS.md, pyproject.toml, verify/run.sh,
audits/*, scripts/generate_figures.py, results/*/summary.json, and docs/*.json.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import tomllib

import pytest

from cft_lmbench.authority import (
    CFT_FP256_COMMIT,
    CFT_FP256_PYTHON_TREE,
    CFT_LANG_VERSION,
)
from cft_lmbench.benchmark.suite import SUITE_VERSION
from cft_lmbench.eval import friction as friction_mod, stats as stats_mod
from cft_lmbench.prompts import PROMPT_VERSION
from cft_lmbench.rocrate.schema import (
    DEFAULT_CRATE_VERSION,
    MANDATORY_AUDIT_SECTIONS,
    MANDATORY_CLAIM_IDS,
)
from cft_lmbench.tiers import TIER_SPECS

REPO_ROOT = Path(__file__).resolve().parents[1]

_HOST_PATH_RE = re.compile(r"/mnt/[a-zA-Z]/Users/|[A-Za-z]:\\Users\\|/home/[a-zA-Z0-9._-]+/")
_PRIVATE_IP_RE = re.compile(
    r"(?:^|[^0-9.])(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(?:[^0-9.]|$)"
)


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _read_json(rel: str) -> dict:
    return json.loads(_read(rel))


def test_authority_version_stage_and_schema_pin_parity():
    """Authority commits, versions, verify/run.sh stages, and audit schema must match 1-to-1."""
    pyproj = tomllib.loads(_read("pyproject.toml"))
    pkg_ver = pyproj["project"]["version"]
    assert pkg_ver == DEFAULT_CRATE_VERSION
    assert SUITE_VERSION == PROMPT_VERSION
    # Major.minor of package version matches lmbench-vX.Y
    assert SUITE_VERSION == f"lmbench-v{'.'.join(pkg_ver.split('.')[:2])}"

    readme = _read("README.md")
    agents = _read("AGENTS.md")
    instr = _read("audits/AUDITOR_INSTRUCTIONS.md")
    tmpl = _read("audits/AUDIT_TEMPLATE.md")
    schema = _read_json("audits/audit_report.schema.json")
    manifest = _read_json("cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json")
    mech = _read_json("docs/mechanistic_diagnostics.json")

    for name, text in [
        ("README.md", readme),
        ("AGENTS.md", agents),
        ("audits/AUDITOR_INSTRUCTIONS.md", instr),
        ("audits/AUDIT_TEMPLATE.md", tmpl),
    ]:
        assert CFT_FP256_COMMIT in text, f"{name} missing pinned CFT_FP256_COMMIT {CFT_FP256_COMMIT}"

    assert schema["properties"]["target"]["properties"]["cft_fp256_commit"]["const"] == CFT_FP256_COMMIT
    assert manifest["authority_commit"] == CFT_FP256_COMMIT
    assert manifest["suite_version"] == SUITE_VERSION
    assert manifest["prompt_version"] == PROMPT_VERSION
    assert mech["authority_commit"] == CFT_FP256_COMMIT
    assert mech["authority_python_tree"] == CFT_FP256_PYTHON_TREE
    assert mech["scoring_version"] == SUITE_VERSION
    assert CFT_FP256_PYTHON_TREE[:8] in readme
    lang_ver = ".".join(str(x) for x in CFT_LANG_VERSION) if isinstance(CFT_LANG_VERSION, tuple) else str(CFT_LANG_VERSION)
    assert f"v{lang_ver}" in readme or lang_ver in readme

    # No stale pre-pin commit SHAs in tiers.py / README.md / AGENTS.md
    tiers_src = _read("cft_lmbench/tiers.py")
    for stale in ("6196267e", "2cbd7dd1", "f4c4f7ab"):
        assert stale not in tiers_src, f"stale commit {stale} in tiers.py"
        assert stale not in readme, f"stale commit {stale} in README.md"

    # verify/run.sh: every controls-* stage must be in BUDGET_QUICK; stage count matches README
    run_sh = _read("verify/run.sh")
    stages = re.findall(r"(?m)^stage\s+([a-z0-9-]+)\b", run_sh)
    m_quick = re.search(r'(?m)^BUDGET_QUICK="?([^\s"]+)"?', run_sh)
    assert m_quick is not None
    quick_stages = {s.strip() for s in re.split(r"[,\s]+", m_quick.group(1)) if s.strip()}
    control_stages = [s for s in stages if s.startswith("controls-")]
    assert control_stages, "no controls-* stages found in verify/run.sh"
    for cs in control_stages:
        assert cs in quick_stages, f"negative control stage {cs!r} missing from BUDGET_QUICK"
    assert f"{len(stages)}/{len(stages)} stages" in readme


def test_benchmark_suite_table_wilson_ci_and_token_prefixes():
    """README benchmark suite table, Wilson half-widths, and tier token prefixes match code & manifest."""
    readme = _read("README.md")
    manifest = _read_json("cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json")

    assert manifest["n_base_tasks"] == 250
    assert manifest["n_paired_instances"] == 1000
    assert f"0/{manifest['heldout_programs_checked']}" in readme

    # Exact Wilson CI half-widths for N=250 (±6.2 pp) and N=90 (±10.1 pp)
    _, lo250, hi250 = stats_mod.wilson_ci(125, 250)
    hw250 = round(100.0 * (hi250 - lo250) / 2.0, 1)
    _, lo90, hi90 = stats_mod.wilson_ci(45, 90)
    hw90 = round(100.0 * (hi90 - lo90) / 2.0, 1)
    assert f"±{hw250:.1f} pp" in readme
    assert f"±{hw90:.1f} pp" in readme
    assert "±10.3 pp" not in readme, "README must quote exact Wilson ±10.1 pp at N=90, not Wald ±10.3 pp"

    # Family table exact counts vs manifest
    fam_diffs: dict[str, Counter[str]] = {}
    for t in manifest["tasks"]:
        fam_diffs.setdefault(t["family"], Counter())[t["difficulty"]] += 1
    for fam, counts in fam_diffs.items():
        total = sum(counts.values())
        l1, l2, l3, l4 = counts["L1"], counts["L2"], counts["L3"], counts["L4"]
        pat = rf"`{re.escape(fam)}`\s*\|\s*{total}\s*\|\s*{l1}\s*/\s*{l2}\s*/\s*{l3}\s*/\s*{l4}"
        assert re.search(pat, readme), f"README suite table missing/mismatched row for {fam}"

    # Token prefixes: no bogus uppercase OP_01 / DIR_XX; real prefixes exist in TIER_SPECS
    assert "OP_01" not in readme and "DIR_XX" not in readme
    all_surface = set()
    for spec in TIER_SPECS.values():
        all_surface.update(spec.forward.values())
    for pfx in ("op_01", "kw_01", "ty_01", "rm_01", "int_01", "ctl_01", ".dir_01"):
        assert pfx in all_surface, f"expected surface token {pfx} in TIER_SPECS"
    # Contrast invariants bullet count matches prose
    assert "four contrast invariants" not in readme


def test_cross_json_parity_canonical_keys_and_zero_host_leaks():
    """Committed JSONs must agree 1-to-1 on model keys/counts and contain zero host paths or private IPs."""
    mech = _read_json("docs/mechanistic_diagnostics.json")
    fric = _read_json("docs/reasoning_friction.json")
    delta = _read_json("docs/v1_0_vs_v1_3_rescore_delta.json")

    assert list(mech["models"].keys()) == list(fric["models"].keys()) == list(delta["models"].keys())
    # No legacy mismatched keys
    for key in mech["models"]:
        assert not key.endswith("-local"), f"non-canonical model key {key!r}"
        assert "(partial" not in key, f"annotated key {key!r} should be plain canonical model id"

    # 0-mismatch pass counts between mechanistic_diagnostics.json and v1_0_vs_v1_3_rescore_delta.json
    for model, mdata in mech["models"].items():
        d_tiers = delta["models"][model]["tiers"]
        for tier, tinfo in mdata["tiers"].items():
            assert tinfo["overall"]["passed"] == d_tiers[tier]["rescored_passed"], (
                f"pass count mismatch on {model} Tier {tier}"
            )
        # All exact/Holm p-values strictly positive (> 0.0)
        for pair, pm in mdata["paired_mcnemar"].items():
            assert pm["mcnemar_exact_p"] > 0.0, f"{model} {pair} exact p == 0"
            assert pm["mcnemar_holm_p"] > 0.0, f"{model} {pair} holm p == 0"
            assert pm["mcnemar_family_holm_p"] > 0.0, f"{model} {pair} family holm p == 0"

    # Zero host-path or private LAN IP leaks across docs/*.json and results/*/summary.json
    json_files = list((REPO_ROOT / "docs").glob("*.json")) + list((REPO_ROOT / "results").glob("*/summary.json"))
    assert json_files
    for jf in json_files:
        txt = jf.read_text(encoding="utf-8")
        assert not _HOST_PATH_RE.search(txt), f"host path leaked in {jf.relative_to(REPO_ROOT)}"
        assert not _PRIVATE_IP_RE.search(txt), f"private LAN IP leaked in {jf.relative_to(REPO_ROOT)}"


def test_readme_tables_match_json_artifacts_and_no_misplaced_slip_ratios():
    """README mechanistic, rescore-delta, and v1 baseline tables match committed JSONs mechanically."""
    readme = _read("README.md")
    mech = _read_json("docs/mechanistic_diagnostics.json")
    fric = _read_json("docs/reasoning_friction.json")
    delta = _read_json("docs/v1_0_vs_v1_3_rescore_delta.json")

    # 1. Verify v1.0 archived baseline table rows against results/v1_1k_*/summary.json
    for sfile in sorted((REPO_ROOT / "results").glob("v1_1k_*/summary.json")):
        s = json.loads(sfile.read_text(encoding="utf-8"))
        model = s["model"]
        row_pat = rf"(?m)^\|\s*\*\*`{re.escape(model)}`\*\*.*$"
        matches = re.findall(row_pat, readme)
        assert matches, f"README missing rows for {model}"
        v1_row = matches[0]
        for t in ("A", "B", "C", "D"):
            if t in s["tiers"]:
                ov = s["tiers"][t]["overall"]
                assert f"({ov['passed']}/{ov['n']})" in v1_row, f"README v1 row mismatch for {model} Tier {t}"

    # 2. Verify mechanistic table in README against docs/mechanistic_diagnostics.json & reasoning_friction.json
    mech_sec_idx = readme.find("### Mechanistic prior-interference")
    assert mech_sec_idx != -1
    mech_sec = readme[mech_sec_idx:]
    for model, mdata in mech["models"].items():
        row_pat = rf"(?m)^\|\s*\*\*`{re.escape(model)}`\*\*[^\n]+$"
        m = re.search(row_pat, mech_sec)
        assert m is not None, f"README mechanistic table missing row for {model}"
        cols = [c.strip() for c in m.group(0).strip("|").split("|")]
        assert len(cols) >= 7
        td = mdata.get("tier_d_prior_decomposition", {})
        if td.get("n"):
            # Col 1: Tier-D pass count
            assert f"{td['passed']}/{td['n']}" in cols[1], f"{model} Tier-D pass mismatch in README"
            # Col 2: Pure prior leak
            assert str(td["pure_prior_leakage"]) in cols[2], f"{model} pure leak mismatch in README"
            # Col 3: Single-op slip — A4-05 guard: ANY k/n inside this cell MUST satisfy k <= partial_prior_slip!
            assert f"**{td['partial_prior_slip']}**" in cols[3] or str(td["partial_prior_slip"]) in cols[3]
            for num_s, _den_s in re.findall(r"(\d+)/(\d+)", cols[3]):
                assert int(num_s) <= td["partial_prior_slip"], (
                    f"A4-05 regression: fraction {num_s}/{_den_s} in Single-Op Slip cell exceeds {td['partial_prior_slip']}"
                )
            # Col 4: Combined prior share
            assert f"{td['combined_prior_attributed']}/{td['failed']}" in cols[4]
            # Col 6: A4-10 guard: every model with Tier D reports D/A paired compute tax!
            assert "D/A" in cols[6], f"A4-10 regression: {model} mechanistic row must report D/A compute tax"
            da_ratio = fric["models"][model]["paired_compute_tax"]["D_over_A"]["mean_ratio"]
            assert f"{da_ratio:.2f}×" in cols[6], f"{model} D/A ratio {da_ratio:.2f}× missing in README"

    # 3. Verify rescore delta totals in README match docs/v1_0_vs_v1_3_rescore_delta.json
    tot = delta["totals"]
    assert f"{tot['pass_to_fail_count']} `pass → fail`" in readme
    assert f"{tot['fail_to_pass_count']} `fail → pass`" in readme


def test_figures_links_cli_commands_and_audit_kit_consistency():
    """Verify figure labels, zero broken relative links, safe CLI flags, and C-07 statistical symbols."""
    # 1. A4-01: generate_figures.py must never relabel models into unverified families
    gen_src = _read("scripts/generate_figures.py")
    assert "Qwen3.5-35B" not in gen_src
    assert "DeepSeek-R1" not in gen_src

    # 2. Zero broken relative links across repo Markdown files
    md_files = [
        REPO_ROOT / "README.md",
        REPO_ROOT / "AGENTS.md",
        *sorted((REPO_ROOT / "docs").glob("*.md")),
        *sorted((REPO_ROOT / "audits").glob("*.md")),
    ]
    link_re = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
    broken: list[tuple[str, str]] = []
    for mf in md_files:
        text = mf.read_text(encoding="utf-8")
        # Strip fenced code blocks before scanning links
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for target in link_re.findall(stripped):
            t = target.strip().split()[0]
            if t.startswith(("http://", "https://", "mailto:", "#")):
                continue
            path_part = t.split("#", 1)[0]
            if not path_part:
                continue
            resolved = (mf.parent / path_part).resolve()
            if not resolved.exists():
                broken.append((str(mf.relative_to(REPO_ROOT)), t))
    assert broken == [], f"broken relative Markdown link(s): {broken}"

    # 3. Audit kit schema / instructions / template / builder alignment
    instr = _read("audits/AUDITOR_INSTRUCTIONS.md")
    tmpl = _read("audits/AUDIT_TEMPLATE.md")
    builder_src = _read("cft_lmbench/rocrate/builder.py")
    for sec in MANDATORY_AUDIT_SECTIONS:
        assert sec in tmpl, f"AUDIT_TEMPLATE.md missing mandatory section {sec}"
    for cid in MANDATORY_CLAIM_IDS:
        assert cid in instr, f"AUDITOR_INSTRUCTIONS.md missing {cid}"
        assert cid in tmpl, f"AUDIT_TEMPLATE.md missing {cid}"

    # A4-02: every statistical method named in C-07 exists in stats.py / friction.py
    assert callable(stats_mod.wilson_ci)
    assert callable(stats_mod.exact_mcnemar_p)
    assert callable(stats_mod.holm_bonferroni)
    assert callable(friction_mod._paired_bootstrap_ratio_ci)

    # A4-03 / A4-04 / A2-02: audit_stress invocations include --check, pytest uses -p no:cacheprovider,
    # and REPRODUCE.md invokes eval.mechanistic (not raw eval.friction)
    for name, src in [
        ("audits/AUDITOR_INSTRUCTIONS.md", instr),
        ("cft_lmbench/rocrate/builder.py", builder_src),
    ]:
        for line in src.splitlines():
            if "cft_lmbench.benchmark.audit_stress" in line:
                assert "--check" in line, f"{name} invokes audit_stress without --check: {line}"
            if "pytest" in line and "tests/" in line:
                assert "no:cacheprovider" in line, f"{name} invokes pytest without -p no:cacheprovider: {line}"
    assert "cft_lmbench.eval.mechanistic" in builder_src
    assert "-m cft_lmbench.eval.friction" not in builder_src
