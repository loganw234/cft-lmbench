"""RO-Crate 1.2 builder, audit registrar, zip packager, and validator for cft-lmbench.

Builds two cryptographically linked profiles sharing an identical `core_experiment_sha256`:
  - `audit` profile (`include_models=False`, lightweight): source/cft-lmbench, pinned
    source/cft-fp256, compressed raw completion transcripts (`artifacts/evals/completions-archive.tar.gz`)
    for 100% offline mechanical replay, verification receipt, environment snapshot,
    `audits/` protocol/schema/template, `REPRODUCE.md`, read-only `validate.sh`,
    `ro-crate-metadata.json`, `ro-crate-preview.html`, and Tier-1/Tier-2 manifests.
    Any optional `--model-archive` files are linked as external RO-Crate 1.2 Web Data
    Entities pinned by SHA-256 in `artifacts/models/SHA256SUMS.txt`.
  - `full` profile (`include_models=True`): identical `core_experiment_sha256` payload plus
    local copies of all provided `--model-archive` tarballs under `artifacts/models/`.
"""

from __future__ import annotations

from contextlib import contextmanager
import datetime as dt
import gzip
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any
import zipfile

from ..authority import (
    CFT_FP256_COMMIT,
    CFT_FP256_PYTHON_TREE,
    CFT_LANG_VERSION,
    default_cft_fp256_dir,
    load_authority,
    read_git_head,
)
from .audits import (
    ParsedAuditReport,
    build_audit_jsonld_entities,
    discover_audit_reports,
    normalize_audit_slug,
    parse_and_validate_audit,
)
from .manifest import (
    build_crate_manifest,
    build_payload_manifest,
    load_payload_manifest,
    scan_for_leaks,
    sha256_file,
    verify_manifests,
    write_crate_manifest,
    write_payload_manifest,
)
from .preview import render_preview_html
from .schema import (
    APACHE2_LICENSE_URI,
    AuthorMetadata,
    CFT_FP256_REPO_URL,
    CrateArtifactMissingError,
    CrateError,
    CrateValidationError,
    DEFAULT_CRATE_VERSION,
    DEFAULT_RELEASE_BASE_URL,
    DEFAULT_REPO_URL,
    HONEST_FRAMEWORK_URL,
    MIT_LICENSE_URI,
    RO_CRATE_CONTEXT,
    RO_CRATE_SPEC_URI,
    RO_CRATE_VERSION,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PRECOMPRESSED_SUFFIXES: frozenset[str] = frozenset(
    {".gz", ".tgz", ".zip", ".xz", ".bz2", ".zst", ".png", ".jpg", ".jpeg", ".pdf", ".safetensors"}
)

FIGURES_META: tuple[tuple[str, str], ...] = (
    ("tier_profiles.png", "Four-Tier Pass Rate Profiles (Tiers A -> B -> C -> D)"),
    ("tier_d_prior_trap.png", "Tier D Prior-Trap & Prior-Leakage Analysis"),
    ("family_breakdown.png", "Task Family & Language (.cftl vs .cfta) Breakdown"),
    ("difficulty_heatmap.png", "Per-Difficulty & Per-Tier Accuracy Heatmap"),
    ("mechanistic_friction_and_slips.png", "Tier-D Single-Op Prior Slips, Compute Tax & In-Trace Self-Catch"),
    ("phase_a_specialization_rigidity.png", "Phase A (H3/H5): Specialization-Rigidity Law & Bijection-Seed Control"),
    ("phase_a_scaling_and_compute_pairs.png", "Phase A (H4/H6): Qwen3 Scaling Ladder & Cross-Family Test-Time Compute Pairs"),
    ("phase_a_cross_family_leaderboard.png", "Phase A: Complete 27-Arm Cross-Family Leaderboard & Tier-D Decomposition"),
    ("phase_a_opaque_cfta_and_languages.png", "Phase A: Language Asymmetry & Cross-Family Opaque-.cfta Assembly Relief"),
    ("phase_a_mechanistic_diagnostics.png", "Phase A (34,250 Rows): Tier-D Prior Trap, Single-Op Slips & Self-Catch"),
)

# Official RO-Crate 1.2 JSON-LD context vendored for 100% offline validation:
VENDORED_RO_CRATE_CONTEXT_PATH = Path(__file__).resolve().parent / "ro_crate_1_2_context.jsonld"
VENDORED_RO_CRATE_CONTEXT_SHA256 = "27a661f6082735563d9f83145a63876cbe0c0b78624332d3ca05053253eb0d41"

# RO-Crate 1.2 RECOMMENDED checks inapplicable to an independent researcher or external AI providers.
EXEMPT_RECOMMENDED_CHECKS: frozenset[str] = frozenset(
    {
        "ro-crate-1.2_80.2",  # Author organizational affiliation (independent researcher)
        "ro-crate-1.2_80.3",  # Author affiliation Contextual Entity (independent researcher)
        "ro-crate-1.2_89.0",  # Organization ROR @id (external AI providers)
        "ro-crate-1.2_90.1",  # Organization contactPoint (external AI providers)
    }
)


@contextmanager
def _no_bytecode():
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        yield
    finally:
        sys.dont_write_bytecode = prev


def _git_is_dirty(repo_dir: Path) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_dir), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode != 0 or bool(proc.stdout.strip())


def _shallow_clone_commit(src_repo: Path, dst_dir: Path, expected_commit: str | None = None) -> str:
    """Create a clean, single-commit detached git checkout at dst_dir with zero host paths."""
    src_abs = src_repo.resolve()
    actual_head = read_git_head(src_abs)
    if expected_commit is not None and actual_head != expected_commit:
        raise CrateError(
            f"Git HEAD of {src_abs} is {actual_head}, expected {expected_commit}",
            code="crate-commit-mismatch",
        )

    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    file_uri = src_abs.as_uri()
    cmds = [
        ["git", "init", "-q", str(dst_dir)],
        ["git", "-C", str(dst_dir), "fetch", "-q", "--depth", "1", file_uri, "HEAD"],
        ["git", "-C", str(dst_dir), "checkout", "-q", "--detach", "FETCH_HEAD"],
    ]
    for cmd in cmds:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise CrateError(
                f"Git snapshot command failed ({' '.join(cmd)}): {proc.stderr.strip()}",
                code="crate-git-snapshot-failed",
            )

    git_dir = dst_dir / ".git"
    logs_dir = git_dir / "logs"
    if logs_dir.is_dir():
        shutil.rmtree(logs_dir)
    for transient in ("FETCH_HEAD", "ORIG_HEAD"):
        tpath = git_dir / transient
        if tpath.is_file():
            tpath.unlink()

    cloned_head = read_git_head(dst_dir)
    if cloned_head != actual_head:
        raise CrateError(
            f"Cloned HEAD {cloned_head} != source HEAD {actual_head}",
            code="crate-git-snapshot-failed",
        )
    return cloned_head


_HOST_SANITIZE_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"/mnt/[a-zA-Z]/Users/[^/\s\"']+/\.gemini/antigravity/brain/[0-9a-f-]+/scratch/"), "<redacted-scratch>/"),
    (re.compile(r"/mnt/[a-zA-Z]/Users/[^/\s\"']+/source/repos/"), "<repo-parent>/"),
    (re.compile(r"/mnt/[a-zA-Z]/Users/[^/\s\"']+"), "<host-home>"),
    (re.compile(r"[A-Za-z]:\\Users\\[^\\\s\"']+"), "<host-home>"),
    (re.compile(r"/root/cft-llm-work/venv/bin/python[\d.]*"), "python3"),
    (re.compile(r"/root/cft-llm-work/"), "<work-dir>/"),
    (re.compile(r"https?://(?:192\.168\.\d+\.\d+|10\.\d+\.\d+\.\d+|172\.(?:1[6-9]|2\d|3[01])\.\d+\.\d+)(:\d+)?"), r"http://local-server\1"),
)


def _sanitize_host_text(text: str) -> str:
    """Redact machine-local paths and RFC1918 private LAN IPs from staged metadata/logs (A2-04)."""
    out = text
    for pat, repl in _HOST_SANITIZE_SUBS:
        out = pat.sub(repl, out)
    return out


def _write_deterministic_tar_gz(
    out_path: Path,
    members: list[tuple[str, Path]],
    *,
    sanitize_arcname_suffixes: tuple[str, ...] = (),
) -> int:
    """Write a deterministic gzipped tarball (zero mtime/uid/gid, sorted member names)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with out_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                for arcname, src in sorted(members, key=lambda pair: pair[0]):
                    if sanitize_arcname_suffixes and arcname.endswith(sanitize_arcname_suffixes):
                        data = _sanitize_host_text(src.read_text(encoding="utf-8", errors="replace")).encode("utf-8")
                    else:
                        data = src.read_bytes()
                    info = tarfile.TarInfo(name=arcname)
                    info.size = len(data)
                    info.mtime = 0
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    info.mode = 0o644
                    tf.addfile(info, io.BytesIO(data))
                    count += 1
    return count


def _collect_runs_archive(runs_dir: Path, dst_tar_gz: Path) -> dict[str, Any]:
    """Archive archived eval runs (completions/scored/summary/report) into a deterministic tar.gz."""
    allowed_names = {"completions.jsonl", "scored.jsonl", "summary.json", "report.md"}
    members: list[tuple[str, Path]] = []
    run_names: set[str] = set()
    if runs_dir.is_dir():
        for sub in sorted(runs_dir.iterdir()):
            if not sub.is_dir():
                continue
            for fname in sorted(allowed_names):
                f = sub / fname
                if f.is_file():
                    members.append((f"runs/{sub.name}/{fname}", f))
                    run_names.add(sub.name)
    file_count = _write_deterministic_tar_gz(
        dst_tar_gz,
        members,
        sanitize_arcname_suffixes=("/summary.json", "/report.md"),
    )
    return {
        "run_count": len(run_names),
        "runs": sorted(run_names),
        "archived_files": file_count,
        "sha256": sha256_file(dst_tar_gz),
        "bytes": dst_tar_gz.stat().st_size,
    }


def _required_verify_stages(repo_dir: Path) -> list[str]:
    run_sh = repo_dir / "verify" / "run.sh"
    if not run_sh.is_file():
        return []
    return re.findall(r'(?m)^stage\s+([a-z0-9-]+)\s+"', run_sh.read_text(encoding="utf-8"))


def _find_latest_passing_verify_run(
    repo_dir: Path,
    *,
    expected_commit: str | None = None,
) -> Path | None:
    """Return latest complete passing verify/run.sh receipt matching commit & all stages (A2-08)."""
    runs_dir = repo_dir / "verify" / "runs"
    if not runs_dir.is_dir():
        return None
    req_stages = set(_required_verify_stages(repo_dir))
    candidates = sorted((d for d in runs_dir.iterdir() if d.is_dir()), reverse=True)
    for d in candidates:
        stages = d / "stages.jsonl"
        if not stages.is_file():
            continue
        lines = [ln for ln in stages.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            continue
        try:
            parsed = [json.loads(ln) for ln in lines]
        except Exception:
            continue
        if not parsed:
            continue
        if expected_commit is not None:
            commits = {str(r.get("commit") or "") for r in parsed}
            if commits != {expected_commit}:
                continue
        # Latest verdict per stage (supports valid --resume runs with ok-cached)
        latest_by_stage: dict[str, str] = {}
        for r in parsed:
            st = str(r.get("stage") or "")
            v = str(r.get("verdict") or r.get("status") or "")
            if st:
                latest_by_stage[st] = v
        if not latest_by_stage:
            continue
        if req_stages and not req_stages.issubset(latest_by_stage.keys()):
            continue
        if all(v in ("ok", "ok-cached", "PASS") for v in latest_by_stage.values()):
            return d
    return None


def _collect_environment_lock(
    env_dir: Path,
    *,
    date_published: str,
    cft_lmbench_commit: str | None = None,
) -> None:
    """Capture deduplicated Python package lockfile and deterministic runtime metadata."""
    env_dir.mkdir(parents=True, exist_ok=True)
    excluded_sibling_pkgs = {"cft-llm", "cft_llm", "cft-fp256", "cft_fp256"}
    pkgs: dict[str, str] = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata.get("Name") or dist.name or "").strip()
        if not name or name.lower() in excluded_sibling_pkgs:
            continue
        pkgs[name] = str(dist.version).strip()
    lock_lines = [f"{k}=={pkgs[k]}" for k in sorted(pkgs, key=lambda s: s.lower())]
    (env_dir / "requirements-lock.txt").write_text(
        "\n".join(lock_lines) + "\n", encoding="utf-8", newline="\n"
    )
    runtime_meta = {
        "date_published": date_published,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cft_lmbench_commit": cft_lmbench_commit,
        "cft_fp256_commit": CFT_FP256_COMMIT,
        "cft_fp256_python_tree": CFT_FP256_PYTHON_TREE,
        "cft_lang_version": f"{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]}",
        "package_count": len(lock_lines),
    }
    (env_dir / "runtime_environment.json").write_text(
        json.dumps(runtime_meta, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _collect_rescored_overview(staged_repo: Path) -> tuple[list[dict[str, Any]], str]:
    """Summarize hardened `docs/mechanistic_diagnostics.json` for `ro-crate-preview.html` (A2-10)."""
    mech_p = staged_repo / "docs" / "mechanistic_diagnostics.json"
    if not mech_p.is_file():
        return [], "lmbench-v1.3"
    try:
        data = json.loads(mech_p.read_text(encoding="utf-8"))
    except Exception:
        return [], "lmbench-v1.3"
    ver = str(data.get("scoring_version") or "lmbench-v1.3")
    aplus_by_model: dict[str, dict[str, Any]] = {}
    results_dir = staged_repo / "results"
    if results_dir.is_dir():
        for sub in sorted(results_dir.iterdir()):
            if not (sub.name.startswith("v1_2_aplus_") or sub.name.startswith("v1_3_aplus_")):
                continue
            sfile = sub / "summary.json"
            if not sfile.is_file():
                continue
            try:
                sdata = json.loads(sfile.read_text(encoding="utf-8"))
                ap_info = (sdata.get("tiers") or {}).get("A+")
                if isinstance(ap_info, dict):
                    aplus_by_model[str(sdata.get("model") or sub.name)] = ap_info
            except Exception:
                continue
    rows: list[dict[str, Any]] = []
    for model, mdata in (data.get("models") or {}).items():
        tiers_map = dict(mdata.get("tiers") or {})
        if "A+" not in tiers_map and str(model) in aplus_by_model:
            tiers_map["A+"] = aplus_by_model[str(model)]
        def _fmt(t: str) -> str:
            info = tiers_map.get(t)
            if not isinstance(info, dict):
                return "-"
            ov = info.get("overall", info)
            return f"{ov.get('passed', 0)}/{ov.get('n', 0)} ({100.0 * float(ov.get('pass_rate', 0.0)):.1f}%)"
        rows.append({
            "model": str(model),
            "tier_a": _fmt("A"),
            "tier_aplus": _fmt("A+"),
            "tier_b": _fmt("B"),
            "tier_c": _fmt("C"),
            "tier_d": _fmt("D"),
        })
    return rows, ver


def _collect_results_overview(staged_repo: Path) -> list[dict[str, Any]]:
    """Summarize archived `results/v1_1k_*/summary.json` for `ro-crate-preview.html`."""
    results_dir = staged_repo / "results"
    if not results_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for sub in sorted(results_dir.iterdir()):
        if not sub.name.startswith("v1_1k_"):
            continue
        sfile = sub / "summary.json"
        if not sfile.is_file():
            continue
        try:
            data = json.loads(sfile.read_text(encoding="utf-8"))
        except Exception:
            continue
        tiers_map = data.get("tiers", {})
        def _fmt(t: str) -> str:
            info = tiers_map.get(t)
            if not isinstance(info, dict):
                return "-"
            ov = info.get("overall", info)
            return f"{ov.get('passed', 0)}/{ov.get('n', 0)} ({100.0 * float(ov.get('pass_rate', 0.0)):.1f}%)"

        rows.append(
            {
                "model": str(data.get("model") or sub.name),
                "tier_a": _fmt("A"),
                "tier_aplus": _fmt("A+"),
                "tier_b": _fmt("B"),
                "tier_c": _fmt("C"),
                "tier_d": _fmt("D"),
            }
        )
    return rows


def _render_reproduce_md(
    *,
    crate_version: str,
    cft_lmbench_commit: str,
    cft_fp256_commit: str,
    benchmark_manifest_sha256: str | None,
) -> str:
    return f"""# Reproducing `cft-lmbench` v{crate_version} from this RO-Crate

This Research Object Crate (RO-Crate {RO_CRATE_VERSION}) packages the complete source,
pinned formal authority, frozen 250-task × 4-tier benchmark manifest, archived model
completions, verification receipts, and external adversarial audit kit for `cft-lmbench`.

- **`cft-lmbench` commit:** `{cft_lmbench_commit}`
- **Pinned `cft-fp256` authority commit:** `{cft_fp256_commit}` (`python/` tree `{CFT_FP256_PYTHON_TREE}`, lang v{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]})
- **Frozen benchmark manifest SHA-256:** `{benchmark_manifest_sha256 or "n/a"}`

## 1. Zero-Write Cryptographic & Structural Verification (Offline, CPU-Only)

Run from the root of the unpacked RO-Crate without touching any file inside the crate:

```bash
bash validate.sh
```

`validate.sh` sets `PYTHONDONTWRITEBYTECODE=1`, checks secret/cache hygiene, verifies both
Tier-1 (`payload_manifest.json`) and Tier-2 (`crate_manifest.json`) SHA-256 digests, validates
any registered audit reports, and runs `roc-validator` against the vendored offline RO-Crate 1.2
JSON-LD context (zero network traffic).

## 2. Offline Mechanical Replay & Verification Gate (CPU-Only)

Copy or write temporary outputs strictly outside the sealed crate (e.g. `W=/tmp/cft-lmbench-replay`):

```bash
W=$(mktemp -d)
export PYTHONDONTWRITEBYTECODE=1
export CFT_FP256_DIR="$PWD/source/cft-fp256"
export PYTHONPATH="$PWD/source/cft-lmbench"

# 1. Verify pinned authority, frozen manifest, negative controls, and full pytest suite (read-only)
python3 -B -m pytest -p no:cacheprovider source/cft-lmbench/tests

# 2. Verify all 250 reference solutions + planted-fault audit stress controls (fail-closed)
python3 -B -m cft_lmbench.benchmark.audit_stress --check

# 3. Unpack archived raw completions and re-score / recompute mechanistic + friction diagnostics
mkdir -p "$W/evals"
tar -xzf artifacts/evals/completions-archive.tar.gz -C "$W/evals"
python3 -B -m cft_lmbench.eval.mechanistic \\
  --runs-root "$W/evals/runs" \\
  --legacy-v1-0-hold-prompt-changed \\
  --out-mechanistic "$W/mechanistic_recomputed.json" \\
  --out-friction "$W/friction_recomputed.json" \\
  --out-delta "$W/rescore_delta_recomputed.json"

# 4. Prove the sealed crate remained 100% untouched
bash validate.sh
```

## 3. Submitting & Registering External Adversarial Audits

External auditors (human or frontier AI models) follow `audits/AUDITOR_INSTRUCTIONS.md`, fill
out `audits/AUDIT_TEMPLATE.md` pinned to `payload_manifest_sha256` / `core_experiment_sha256`,
save as `audits/reports/<audit_id>.audit.md`, and register into the crate seal layer:

```bash
PYTHONDONTWRITEBYTECODE=1 CFT_FP256_DIR="$PWD/source/cft-fp256" PYTHONPATH="$PWD/source/cft-lmbench" \\
  python3 -B -m cft_lmbench.rocrate register-audits . --zip
```
"""


def _render_validate_sh() -> str:
    return """#!/usr/bin/env bash
set -euo pipefail

CRATE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONDONTWRITEBYTECODE=1
export CFT_FP256_DIR="$CRATE_DIR/source/cft-fp256"
export PYTHONPATH="$CRATE_DIR/source/cft-lmbench${PYTHONPATH:+:$PYTHONPATH}"

PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    if [ -n "${VIRTUAL_ENV:-}" ] && [ -x "${VIRTUAL_ENV}/bin/python" ]; then
        PYTHON="${VIRTUAL_ENV}/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON="$(command -v python3)"
    elif command -v python >/dev/null 2>&1; then
        PYTHON="$(command -v python)"
    else
        echo "FATAL: no Python 3 interpreter found (set PYTHON=/path/to/python3)" >&2
        exit 127
    fi
fi

"$PYTHON" -B -m cft_lmbench.rocrate validate "$CRATE_DIR" "$@"
"""


def _compact_entity(node: dict[str, Any]) -> dict[str, Any]:
    """Unwrap 1-element lists per RO-Crate 1.2 compact JSON-LD recommendation (ro-crate-1.2_57.1)."""
    out: dict[str, Any] = {}
    for k, v in node.items():
        if isinstance(v, list) and len(v) == 1:
            out[k] = v[0]
        else:
            out[k] = v
    return out


def _build_rocrate_metadata(
    *,
    crate_dir: Path,
    crate_version: str,
    crate_profile: str,
    date_published: str,
    author: AuthorMetadata,
    doi: str | None,
    payload_manifest: dict[str, Any],
    include_models: bool,
    model_records: list[dict[str, Any]],
    release_base_url: str,
    audits: list[ParsedAuditReport],
) -> dict[str, Any]:
    """Assemble a strict RO-Crate 1.2 JSON-LD graph (`ro-crate-metadata.json`)."""
    cft_lmbench_commit = payload_manifest["cft_lmbench_commit"]
    cft_fp256_commit = payload_manifest["cft_fp256_commit"]
    payload_sha = payload_manifest["payload_manifest_sha256"]

    def file_entity(
        rel_id: str,
        *,
        types: str | list[str] = "File",
        name: str,
        description: str,
        encoding_format: str,
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        p = crate_dir / rel_id
        node: dict[str, Any] = {
            "@id": rel_id,
            "@type": types,
            "name": name,
            "description": description,
            "encodingFormat": encoding_format,
            "contentSize": str(p.stat().st_size),
            "sha256": sha256_file(p),
        }
        if extra:
            node.update(extra)
        return node

    graph: list[dict[str, Any]] = []

    # 1. RO-Crate 1.2 Metadata File Descriptor
    graph.append(
        {
            "@id": "ro-crate-metadata.json",
            "@type": "CreativeWork",
            "conformsTo": {"@id": RO_CRATE_SPEC_URI},
            "about": {"@id": "./"},
        }
    )

    # 2. Root Data Entity ("./")
    root_has_part: list[dict[str, str]] = [
        {"@id": "REPRODUCE.md"},
        {"@id": "validate.sh"},
        {"@id": "payload_manifest.json"},
        {"@id": "source/"},
        {"@id": "artifacts/"},
        {"@id": "environment/"},
        {"@id": "audits/"},
    ]
    if not include_models:
        for rec in model_records:
            root_has_part.append({"@id": f"{release_base_url}/{rec['filename']}"})

    audit_entities: list[dict[str, Any]] = []
    audit_file_refs: list[dict[str, str]] = []
    audit_review_refs: list[dict[str, str]] = []
    seen_audit_node_ids: set[str] = set()
    for a in audits:
        ents, frefs = build_audit_jsonld_entities(a)
        for ent in ents:
            eid = str(ent.get("@id", ""))
            if eid in seen_audit_node_ids:
                continue
            seen_audit_node_ids.add(eid)
            audit_entities.append(ent)
            if ent.get("@type") == "Review":
                audit_review_refs.append({"@id": eid})
        for fr in frefs:
            audit_file_refs.append({"@id": fr})

    publisher_id = "#org-author-affiliation" if author.affiliation else author.entity_id
    id_value = doi or f"{DEFAULT_REPO_URL}/releases/tag/v{crate_version}"
    id_prop_type = "https://registry.identifiers.org/registry/doi" if doi else "URL"

    provenance_actions = [
        {"@id": "#action-freeze-benchmark"},
        {"@id": "#action-eval-models"},
        {"@id": "#action-verify-gate"},
    ]
    root_entity: dict[str, Any] = {
        "@id": "./",
        "@type": "Dataset",
        "name": f"cft-lmbench v{crate_version}: Semantic-Shift Formal-System Benchmark (RO-Crate {RO_CRATE_VERSION}, {crate_profile})",
        "description": (
            "Reproducible RO-Crate 1.2 research package for cft-lmbench: a 250-task x 4-tier "
            "semantic-shift benchmark (Canonical A, Opaque-Names B, Opaque-Tokens C, Permuted-Semantics D, "
            "plus Canonical-Table control A+) over the dual-abstraction .cftl/.cfta formal languages "
            f"from pinned cft-fp256 (commit {cft_fp256_commit}, lang v{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]}). "
            f"Immutable payload_manifest_sha256={payload_sha}."
        ),
        "version": crate_version,
        "datePublished": date_published,
        "identifier": {"@id": "#crate-identifier"},
        "url": DEFAULT_REPO_URL,
        "license": {"@id": MIT_LICENSE_URI},
        "author": {"@id": author.entity_id},
        "publisher": {"@id": publisher_id},
        "keywords": [
            "large language models",
            "semantic shift",
            "in-context learning",
            "formal languages",
            "IEEE 754",
            "prior interference",
            "reproducible research",
            "RO-Crate",
            "adversarial audit",
        ],
        "hasPart": root_has_part,
        "mentions": provenance_actions
        + [
            {"@id": "#lang-cftl"},
            {"@id": "#lang-cfta"},
            {"@id": HONEST_FRAMEWORK_URL},
        ],
        "mainEntity": {"@id": "source/cft-lmbench/README.md"},
    }
    if audit_review_refs:
        root_entity["review"] = audit_review_refs
    graph.append(root_entity)

    # 3. Top-level files (excluding ro-crate-metadata.json, ro-crate-preview.html, crate_manifest.json)
    graph.extend(
        [
            file_entity(
                "REPRODUCE.md",
                name="End-to-End Reproduction Guide",
                description="Step-by-step read-only offline verification, rescore, and friction analysis guide.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "validate.sh",
                types=["File", "SoftwareSourceCode"],
                name="Read-Only RO-Crate Validator Helper (validate.sh)",
                description="Runs `cft_lmbench.rocrate validate .` with PYTHONDONTWRITEBYTECODE=1.",
                encoding_format="text/x-shellscript",
                extra={"programmingLanguage": {"@id": "#lang-bash"}},
            ),
            file_entity(
                "payload_manifest.json",
                name="Immutable Experiment Payload SHA-256 Manifest",
                description=(
                    "Tier-1 cryptographic manifest hashing all immutable experiment payload files "
                    f"(payload_manifest_sha256={payload_sha}); pinned by every external audit report."
                ),
                encoding_format="application/json",
            ),
        ]
    )

    # 4. Source repositories (`source/cft-lmbench/` and pinned `source/cft-fp256/`)
    source_files_spec: list[tuple[str, str | list[str], str, str, str, dict[str, Any] | None]] = [
        ("source/cft-lmbench/README.md", "File", "cft-lmbench Repository README", "Benchmark design, results, and reproduction overview.", "text/markdown", None),
        ("source/cft-lmbench/LICENSE", "File", "cft-lmbench License", "License governing cft-lmbench code, benchmark, and artifacts.", "text/plain", None),
        ("source/cft-lmbench/pyproject.toml", "File", "Python Package Configuration", "Package metadata and dependency declarations.", "application/toml", None),
        (
            "source/cft-lmbench/verify/run.sh",
            ["File", "SoftwareSourceCode"],
            "Front-Door Mechanical Verification Gate (verify/run.sh)",
            "HonestFramework verification gate with planted-fault negative controls.",
            "text/x-shellscript",
            {"programmingLanguage": {"@id": "#lang-bash"}},
        ),
        (
            "source/cft-lmbench/cft_lmbench/authority.py",
            ["File", "SoftwareSourceCode"],
            "Pinned Authority Loader (authority.py)",
            "Loads cft-fp256 and refuses commit, python/ tree, version, or dirty drift.",
            "text/x-python",
            {"programmingLanguage": {"@id": "#lang-python"}},
        ),
        (
            "source/cft-lmbench/cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json",
            "File",
            "Frozen 250-Task cft-lmbench Manifest",
            "Cryptographically pins all 250 tasks, references, and 4-tier prompt bundle hashes.",
            "application/json",
            None,
        ),
        ("source/cft-lmbench/docs/LEDGER.md", "File", "Append-Only Verification & Experiment Ledger", "Chronological record of runs, catches, and rescore audits.", "text/markdown", None),
        ("source/cft-lmbench/docs/EXPERIMENT_PLAN.md", "File", "Pre-Registered Experiment Plan (lmbench-v1.3)", "Confirmatory hypotheses H1-H6, Holm-Bonferroni family, per-model serving matrix, and staged L40S / >=80GB execution plan.", "text/markdown", None),
        ("source/cft-lmbench/docs/v1_0_vs_v1_1_rescore_delta.json", "File", "v1.0 vs v1.1 Hardened Rescore Delta JSON", "Historical task-level pass/fail delta across all 5,672 archived completions under v1.1.", "application/json", None),
        ("source/cft-lmbench/docs/v1_0_vs_v1_2_rescore_delta.json", "File", "v1.0 vs v1.2 Hardened Rescore Delta JSON", "Historical task-level pass/fail delta across all 5,672 archived completions under v1.2.", "application/json", None),
        ("source/cft-lmbench/docs/v1_0_vs_v1_3_rescore_delta.json", "File", "v1.0 vs v1.3 Hardened Rescore Delta JSON", "Exact task-level pass->fail and fail->pass delta across all 5,672 archived completions under v1.3.", "application/json", None),
        ("source/cft-lmbench/docs/aplus_control_deepseek.json", "File", "DeepSeek Tier A+ (canonical-table) Control Analysis JSON", "Paired A / A+ / B / C / D McNemar, Holm-Bonferroni, and compute-tax controls on deepseek-chat and deepseek-reasoner.", "application/json", None),
        ("source/cft-lmbench/docs/reasoning_friction.json", "File", "Reasoning Friction & Calibration Analysis JSON", "Paired bootstrap compute-tax ratios, fail-vs-pass calibration, and Tier B/C self-catch rates.", "application/json", None),
        ("source/cft-lmbench/docs/mechanistic_diagnostics.json", "File", "Tier-D Single-Op Slips & Failure-Bucket Diagnostics JSON", "Pure prior leakage vs single-operator prior slips and authority-verified 11-bucket failure breakdown.", "application/json", None),
        ("source/cft-lmbench/docs/phase_a_mechanistic_diagnostics.json", "File", "Phase A 28-Arm Mechanistic Diagnostics JSON (34,250 Completions)", "Full 28-arm Phase A (lmbench-v1.3) 0-flip offline CPU replay: exact Wilson/McNemar/Holm stats, 11-bucket failures, and 338 single-op prior slips.", "application/json", None),
        ("source/cft-lmbench/docs/phase_a_reasoning_friction.json", "File", "Phase A 28-Arm Reasoning Friction & Affect JSON (34,250 Completions)", "Full 28-arm Phase A paired bootstrap compute-tax ratios, B/C canonical self-catch rates, and exploratory discourse affect/backtracking diagnostics.", "application/json", None),
        ("source/cft-lmbench/results/phase_a_l40s_SHA256SUMS.txt", "File", "Phase A Raw Artifact SHA-256 Checksums (84 Files / 34,250 Rows)", "Cryptographic SHA-256 manifest verifying all 28 Phase A completions.jsonl, summary.json, and report.md files pulled from RunPod L40S.", "text/plain", None),
    ]
    for fig_name, fig_desc in FIGURES_META:
        source_files_spec.append(
            (f"source/cft-lmbench/docs/figures/{fig_name}", "File", fig_desc, f"Publication figure: {fig_desc}.", "image/png", None)
        )

    lmbench_parts: list[dict[str, str]] = []
    lmbench_file_nodes: list[dict[str, Any]] = []
    for rel_id, types, name, desc, fmt, extra in source_files_spec:
        if (crate_dir / rel_id).is_file():
            lmbench_parts.append({"@id": rel_id})
            lmbench_file_nodes.append(
                file_entity(rel_id, types=types, name=name, description=desc, encoding_format=fmt, extra=extra)
            )

    fp256_parts: list[dict[str, str]] = []
    fp256_file_nodes: list[dict[str, Any]] = []
    for rel_id, name, desc, fmt in (
        ("source/cft-fp256/LICENSE", "cft-fp256 Apache-2.0 License", "Apache-2.0 license for pinned cft-fp256.", "text/plain"),
        ("source/cft-fp256/README.md", "cft-fp256 Repository README", "Documentation for the cft-fp256 golden reference compiler and simulator.", "text/markdown"),
    ):
        if (crate_dir / rel_id).is_file():
            fp256_parts.append({"@id": rel_id})
            fp256_file_nodes.append(file_entity(rel_id, name=name, description=desc, encoding_format=fmt))

    graph.extend(
        [
            {
                "@id": "source/",
                "@type": "Dataset",
                "name": "Pinned Source Repositories",
                "description": "Clean single-commit git snapshots of cft-lmbench and pinned cft-fp256.",
                "hasPart": [{"@id": "source/cft-lmbench/"}, {"@id": "source/cft-fp256/"}],
            },
            {
                "@id": "source/cft-lmbench/",
                "@type": "Dataset",
                "name": "cft-lmbench Source Repository Snapshot",
                "description": f"Clean single-commit git checkout of cft-lmbench at commit {cft_lmbench_commit}.",
                "url": DEFAULT_REPO_URL,
                "version": cft_lmbench_commit,
                "author": {"@id": author.entity_id},
                "hasPart": lmbench_parts,
            },
            {
                "@id": "source/cft-fp256/",
                "@type": "Dataset",
                "name": "Pinned cft-fp256 Formal Authority Snapshot",
                "description": (
                    f"Pinned single-commit git checkout of cft-fp256 at commit {cft_fp256_commit} "
                    f"(python/ tree {CFT_FP256_PYTHON_TREE}, lang v{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]})."
                ),
                "url": CFT_FP256_REPO_URL,
                "version": cft_fp256_commit,
                "license": {"@id": APACHE2_LICENSE_URI},
                "hasPart": fp256_parts,
            },
        ]
    )
    graph.extend(lmbench_file_nodes)
    graph.extend(fp256_file_nodes)

    # 5. Artifacts (`artifacts/evals/`, `artifacts/models/`, optional `artifacts/verification/`)
    artifacts_has_part: list[dict[str, str]] = [
        {"@id": "artifacts/evals/"},
        {"@id": "artifacts/models/"},
    ]
    verify_receipt_dir = crate_dir / "artifacts" / "verification" / "verify-run-receipt"
    if verify_receipt_dir.is_dir():
        artifacts_has_part.append({"@id": "artifacts/verification/"})

    graph.append(
        {
            "@id": "artifacts/",
            "@type": "Dataset",
            "name": "Experimental Evaluation, Model, and Verification Artifacts",
            "description": "Archived model completions for offline replay, model checksums/links, and verify/run.sh receipts.",
            "hasPart": artifacts_has_part,
        }
    )

    evals_parts = [{"@id": "artifacts/evals/completions-archive.tar.gz"}, {"@id": "artifacts/evals/archive_manifest.json"}]
    graph.extend(
        [
            {
                "@id": "artifacts/evals/",
                "@type": "Dataset",
                "name": "Archived Raw Evaluation Completions",
                "description": "Deterministic compressed archive of raw JSONL completions and per-run summaries for offline rescoring.",
                "hasPart": evals_parts,
            },
            file_entity(
                "artifacts/evals/completions-archive.tar.gz",
                name="Compressed Raw Evaluation Transcripts Archive",
                description="Deterministic gzipped tar archive of runs/*/completions.jsonl, scored.jsonl, summary.json, and report.md.",
                encoding_format="application/gzip",
            ),
            file_entity(
                "artifacts/evals/archive_manifest.json",
                name="Evaluation Archive Manifest",
                description="Run inventory, file count, byte size, and SHA-256 of completions-archive.tar.gz.",
                encoding_format="application/json",
            ),
        ]
    )

    models_parts: list[dict[str, str]] = [
        {"@id": "artifacts/models/SHA256SUMS.txt"},
        {"@id": "artifacts/models/models_manifest.json"},
    ]
    for rec in model_records:
        fname = rec["filename"]
        if include_models:
            rel = f"artifacts/models/{fname}"
            models_parts.append({"@id": rel})
            graph.append(
                file_entity(
                    rel,
                    name=f"Model/Adapter Archive: {fname}",
                    description=rec.get("description") or f"Bundled model/adapter archive {fname} (full profile).",
                    encoding_format="application/gzip",
                )
            )
        else:
            ext_url = f"{release_base_url}/{fname}"
            graph.append(
                {
                    "@id": ext_url,
                    "@type": "File",
                    "name": f"External Model/Adapter Archive: {fname}",
                    "description": (
                        f"Referenced externally in the lightweight audit profile; verify SHA-256 against "
                        "artifacts/models/SHA256SUMS.txt."
                    ),
                    "encodingFormat": "application/gzip",
                    "sdDatePublished": date_published,
                    "sha256": rec["sha256"],
                    "contentSize": str(rec["bytes"]),
                }
            )

    graph.extend(
        [
            {
                "@id": "artifacts/models/",
                "@type": "Dataset",
                "name": "Model Metadata & Optional Adapter/Weight Archives",
                "description": (
                    "SHA-256 checksums and model metadata; "
                    + (
                        "bundles all provided model/adapter archives locally (full profile)."
                        if include_models
                        else "links any external model/adapter archives via SHA-256 (lightweight audit profile)."
                    )
                ),
                "hasPart": models_parts,
            },
            file_entity(
                "artifacts/models/SHA256SUMS.txt",
                name="Packaged Artifact & Model SHA-256 Checksums",
                description="Canonical SHA-256 checksums binding eval archives and any optional model/adapter tarballs.",
                encoding_format="text/plain",
            ),
            file_entity(
                "artifacts/models/models_manifest.json",
                name="Evaluated Model & External Archive Manifest",
                description="Structured metadata for packaged or externally referenced model/adapter archives.",
                encoding_format="application/json",
            ),
        ]
    )

    if verify_receipt_dir.is_dir():
        vr_parts: list[dict[str, str]] = []
        stages_rel = "artifacts/verification/verify-run-receipt/stages.jsonl"
        if (crate_dir / stages_rel).is_file():
            vr_parts.append({"@id": stages_rel})
            graph.append(
                file_entity(
                    stages_rel,
                    name="Verification Gate Stage Record (stages.jsonl)",
                    description="Per-stage mechanical verdicts and timings from verify/run.sh.",
                    encoding_format="application/x-ndjson",
                )
            )
        graph.extend(
            [
                {
                    "@id": "artifacts/verification/verify-run-receipt/",
                    "@type": "Dataset",
                    "name": "Latest verify/run.sh Execution Receipt",
                    "description": "Stage logs and stages.jsonl from the latest passing verify/run.sh run.",
                    "hasPart": vr_parts,
                },
                {
                    "@id": "artifacts/verification/",
                    "@type": "Dataset",
                    "name": "Mechanical Verification Receipts",
                    "description": "Archived output of verify/run.sh.",
                    "hasPart": [{"@id": "artifacts/verification/verify-run-receipt/"}],
                },
            ]
        )

    # 6. Environment
    graph.extend(
        [
            {
                "@id": "environment/",
                "@type": "Dataset",
                "name": "Software & Runtime Environment Locks",
                "description": "Deduplicated Python package lockfile and pinned authority runtime metadata.",
                "hasPart": [
                    {"@id": "environment/requirements-lock.txt"},
                    {"@id": "environment/runtime_environment.json"},
                ],
            },
            file_entity(
                "environment/requirements-lock.txt",
                name="Exact Deduplicated Python Environment Lockfile",
                description="Sorted package==version freeze of the Python environment used to seal the crate.",
                encoding_format="text/plain",
            ),
            file_entity(
                "environment/runtime_environment.json",
                name="Runtime & Authority Environment Metadata",
                description="Python version, platform summary, and pinned cft-fp256 authority digests.",
                encoding_format="application/json",
            ),
        ]
    )

    # 7. Audits
    graph.extend(
        [
            {
                "@id": "audits/",
                "@type": "Dataset",
                "name": "External Adversarial Audit Protocol, Schema & Reports",
                "description": "Instructions, Markdown template, JSON Schema 2020-12, and registered audit reports.",
                "hasPart": [
                    {"@id": "audits/README.md"},
                    {"@id": "audits/AUDITOR_INSTRUCTIONS.md"},
                    {"@id": "audits/AUDIT_TEMPLATE.md"},
                    {"@id": "audits/audit_report.schema.json"},
                    {"@id": "audits/reports/"},
                ],
            },
            file_entity(
                "audits/README.md",
                name="Multi-Model Audit Workflow Documentation",
                description="Explains two-tier cryptographic manifest binding and audit registration CLI.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "audits/AUDITOR_INSTRUCTIONS.md",
                name="External Adversarial Audit Protocol",
                description="Read-only adversarial audit instructions, claim list C-01..C-08, and verdict rubric.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "audits/AUDIT_TEMPLATE.md",
                name="Adversarial Audit Report Template",
                description="Single-file YAML-frontmatter + Markdown template for external auditors.",
                encoding_format="text/markdown",
            ),
            file_entity(
                "audits/audit_report.schema.json",
                types=["File", "CreativeWork"],
                name="Audit Report Frontmatter JSON Schema (Draft 2020-12)",
                description="Machine-enforced schema validating every submitted audit report.",
                encoding_format="application/schema+json",
            ),
            file_entity(
                "audits/reports/README.md",
                name="Submitted Audit Reports Directory Guide",
                description="Naming conventions and registration instructions for *.audit.md reports.",
                encoding_format="text/markdown",
            ),
            {
                "@id": "audits/reports/",
                "@type": "Dataset",
                "name": "Submitted Adversarial Audit Reports",
                "description": f"Contains {len(audits)} validated external audit report(s) (*.audit.md).",
                "hasPart": [{"@id": "audits/reports/README.md"}, *audit_file_refs],
            },
        ]
    )

    # 8. Contextual Entities
    contact_id = "#contact-author"
    primary_email = author.emails[0] if author.emails else "logan@loganw.dev"
    person_node: dict[str, Any] = {
        "@id": author.entity_id,
        "@type": "Person",
        "name": author.name,
        "email": list(author.emails) if len(author.emails) > 1 else primary_email,
        "contactPoint": {"@id": contact_id},
    }
    if author.affiliation:
        person_node["affiliation"] = {"@id": "#org-author-affiliation"}
        graph.append({"@id": "#org-author-affiliation", "@type": "Organization", "name": author.affiliation})

    graph.extend(
        [
            {
                "@id": "#crate-identifier",
                "@type": "PropertyValue",
                "name": f"cft-lmbench v{crate_version} Identifier",
                "propertyID": id_prop_type,
                "value": id_value,
                "url": id_value,
            },
            {
                "@id": contact_id,
                "@type": "ContactPoint",
                "name": f"{author.name} Research Contact",
                "contactType": "research correspondence",
                "email": primary_email,
                "identifier": primary_email,
                "url": DEFAULT_REPO_URL,
            },
            person_node,
            {
                "@id": MIT_LICENSE_URI,
                "@type": "CreativeWork",
                "name": "MIT License",
                "identifier": "MIT",
                "url": MIT_LICENSE_URI,
                "description": "MIT License governing cft-lmbench code, benchmark definitions, and artifacts.",
            },
            {
                "@id": APACHE2_LICENSE_URI,
                "@type": "CreativeWork",
                "name": "Apache License 2.0",
                "identifier": "Apache-2.0",
                "url": APACHE2_LICENSE_URI,
                "description": "Apache License 2.0 governing pinned cft-fp256 authority.",
            },
            {
                "@id": "#lang-python",
                "@type": "ComputerLanguage",
                "name": "Python",
                "alternateName": "py",
                "version": "3.12",
                "url": "https://www.python.org/",
            },
            {
                "@id": "#lang-bash",
                "@type": "ComputerLanguage",
                "name": "Bash",
                "alternateName": "sh",
                "version": "5.2",
                "url": "https://www.gnu.org/software/bash/",
            },
            {
                "@id": "#lang-cftl",
                "@type": "ComputerLanguage",
                "name": "CFTL (.cftl)",
                "alternateName": "cftl",
                "version": f"{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]}",
                "url": CFT_FP256_REPO_URL,
                "description": "High-level declarative IEEE 754 dynamical systems language from cft-fp256.",
            },
            {
                "@id": "#lang-cfta",
                "@type": "ComputerLanguage",
                "name": "CFTA (.cfta)",
                "alternateName": "cfta",
                "version": f"{CFT_LANG_VERSION[0]}.{CFT_LANG_VERSION[1]}",
                "url": CFT_FP256_REPO_URL,
                "description": "Low-level bit-exact IEEE 754 tile sequencer assembly language from cft-fp256.",
            },
            {
                "@id": HONEST_FRAMEWORK_URL,
                "@type": "CreativeWork",
                "name": "HonestFramework Verification Discipline",
                "url": HONEST_FRAMEWORK_URL,
                "description": "Mechanical verification, planted-fault negative control, and append-only ledger discipline.",
            },
            {
                "@id": "#action-freeze-benchmark",
                "@type": "CreateAction",
                "name": "Freeze 250-Task x 4-Tier Semantic-Shift Benchmark Manifest",
                "description": "Verified 250 reference solutions across Tiers A, B, C, and D against pinned cft-fp256.",
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": [{"@id": "source/cft-lmbench/"}, {"@id": "source/cft-fp256/"}],
                "result": (
                    [{"@id": "source/cft-lmbench/cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json"}]
                    if (crate_dir / "source/cft-lmbench/cft_lmbench/benchmark/benchmark_lmbench_v1_manifest.json").is_file()
                    else [{"@id": "source/cft-lmbench/"}]
                ),
            },
            {
                "@id": "#action-eval-models",
                "@type": "CreateAction",
                "name": "Evaluate Frontier and Local Models Across Semantic-Shift Tiers",
                "description": "Evaluated API and local models across Tiers A-D and archived raw completions for offline rescoring.",
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": [{"@id": "source/cft-lmbench/"}, {"@id": "source/cft-fp256/"}],
                "result": [{"@id": "artifacts/evals/"}],
            },
            {
                "@id": "#action-verify-gate",
                "@type": "CreateAction",
                "name": "Execute Front-Door Mechanical Verification Gate (verify/run.sh)",
                "description": "Verified authority pin, pytest suite, planted-fault negative controls, and audit stress checks.",
                "actionStatus": "http://schema.org/CompletedActionStatus",
                "agent": {"@id": author.entity_id},
                "instrument": (
                    {"@id": "source/cft-lmbench/verify/run.sh"}
                    if (crate_dir / "source/cft-lmbench/verify/run.sh").is_file()
                    else {"@id": "source/cft-lmbench/"}
                ),
                "object": [{"@id": "source/cft-lmbench/"}, {"@id": "source/cft-fp256/"}],
                "result": (
                    [{"@id": "artifacts/verification/verify-run-receipt/"}]
                    if verify_receipt_dir.is_dir()
                    else [{"@id": "source/cft-lmbench/"}]
                ),
            },
        ]
    )

    # 9. Registered external audit entities
    graph.extend(audit_entities)

    return {
        "@context": RO_CRATE_CONTEXT,
        "@graph": [_compact_entity(node) for node in graph],
    }


@contextmanager
def _vendored_rocrate_1_2_context():
    """Serve ONLY `https://w3id.org/ro/crate/1.2/context` from the SHA-256-pinned vendored file."""
    if not VENDORED_RO_CRATE_CONTEXT_PATH.is_file():
        yield
        return
    raw_bytes = VENDORED_RO_CRATE_CONTEXT_PATH.read_bytes()
    actual_sha = sha256_file(VENDORED_RO_CRATE_CONTEXT_PATH)
    if actual_sha != VENDORED_RO_CRATE_CONTEXT_SHA256:
        raise CrateValidationError(
            f"Vendored RO-Crate 1.2 context SHA-256 mismatch: {actual_sha} != {VENDORED_RO_CRATE_CONTEXT_SHA256}",
            code="rocrate-context-corrupt",
        )
    parsed_doc = json.loads(raw_bytes.decode("utf-8"))
    target_urls = {
        RO_CRATE_CONTEXT,
        RO_CRATE_CONTEXT.rstrip("/") + "/",
        "https://www.researchobject.org/ro-crate/1.2/context.jsonld",
    }

    import requests
    from requests.sessions import Session as RequestsSession
    from rdflib.plugins.shared.jsonld import context as jsonld_context
    from rdflib.plugins.shared.jsonld import util as jsonld_util
    from rocrate_validator.utils import document_loader as rv_doc_loader
    from rocrate_validator.utils.http import HttpRequester

    orig_fetch = rv_doc_loader._fetch_json_ld
    orig_install_loader = rv_doc_loader.install_document_loader
    orig_util_s2j = jsonld_util.source_to_json
    orig_ctx_s2j = jsonld_context.source_to_json
    base_rdflib_s2j = rv_doc_loader._original_source_to_json
    orig_http_getattr = HttpRequester.__getattr__
    orig_session_send = RequestsSession.send
    prev_auto_warm = os.environ.get("ROCRATE_VALIDATOR_AUTO_WARM")

    def _vendored_response(url: str, method: str = "GET") -> requests.Response:
        resp = requests.Response()
        resp.status_code = 200
        resp._content = raw_bytes if method.upper() != "HEAD" else b""
        resp.url = url
        resp.headers["Content-Type"] = "application/ld+json"
        return resp

    def _local_fetch(url: str) -> Any:
        if isinstance(url, str) and url in target_urls:
            return parsed_doc
        raise CrateValidationError(
            f"Offline RO-Crate validation blocked unexpected remote JSON-LD fetch: {url!r}",
            code="rocrate-offline-network-blocked",
        )

    def _local_s2j(source: Any, fragment_id: Any = None, extract_all_scripts: bool = False):
        if isinstance(source, str) and source in target_urls:
            return parsed_doc, None
        if isinstance(source, str) and source.startswith(("http://", "https://")):
            raise CrateValidationError(
                f"Offline RO-Crate validation blocked unexpected remote source_to_json: {source!r}",
                code="rocrate-offline-network-blocked",
            )
        return base_rdflib_s2j(source, fragment_id, extract_all_scripts)

    def _local_http_getattr(self: Any, name: str):
        orig_callable = orig_http_getattr(self, name)
        if name.lower() not in {"get", "head", "post", "put", "delete", "patch", "request", "fetch_fresh"}:
            return orig_callable

        def _wrapped(url: str, *args: Any, **kwargs: Any):
            if isinstance(url, str) and url in target_urls:
                return _vendored_response(url, method="HEAD" if name.lower() == "head" else "GET")
            raise CrateValidationError(
                f"Offline RO-Crate validation blocked unexpected HTTP {name.upper()} to {url!r}",
                code="rocrate-offline-network-blocked",
            )

        return _wrapped

    def _local_session_send(self: Any, request: Any, **kwargs: Any):
        req_url = getattr(request, "url", None)
        if isinstance(req_url, str) and req_url in target_urls:
            return _vendored_response(req_url, method=str(getattr(request, "method", "GET")))
        raise CrateValidationError(
            f"Offline RO-Crate validation blocked unexpected requests.Session.send to {req_url!r}",
            code="rocrate-offline-network-blocked",
        )

    def _noop_install_loader(*args: Any, **kwargs: Any) -> None:
        return None

    os.environ["ROCRATE_VALIDATOR_AUTO_WARM"] = "0"
    rv_doc_loader._fetch_json_ld = _local_fetch
    rv_doc_loader.install_document_loader = _noop_install_loader
    jsonld_util.source_to_json = _local_s2j
    jsonld_context.source_to_json = _local_s2j
    HttpRequester.__getattr__ = _local_http_getattr  # type: ignore[method-assign]
    RequestsSession.send = _local_session_send  # type: ignore[method-assign]
    try:
        yield
    finally:
        if prev_auto_warm is None:
            os.environ.pop("ROCRATE_VALIDATOR_AUTO_WARM", None)
        else:
            os.environ["ROCRATE_VALIDATOR_AUTO_WARM"] = prev_auto_warm
        rv_doc_loader._fetch_json_ld = orig_fetch
        rv_doc_loader.install_document_loader = orig_install_loader
        jsonld_util.source_to_json = orig_util_s2j
        jsonld_context.source_to_json = orig_ctx_s2j
        HttpRequester.__getattr__ = orig_http_getattr  # type: ignore[method-assign]
        RequestsSession.send = orig_session_send  # type: ignore[method-assign]


def run_roc_validator(
    crate_dir: Path,
    *,
    strict_recommended: bool = True,
    check_remote_urls: bool = False,
) -> dict[str, Any]:
    """Validate crate_dir against official `roc-validator` `ro-crate-1.2` profile (cold-cache offline)."""
    try:
        from rocrate_validator import models, services
    except ImportError as exc:
        raise CrateValidationError(
            "roc-validator is not installed (`pip install roc-validator`).",
            code="rocrate-validator-missing",
        ) from exc

    severity = models.Severity.RECOMMENDED if strict_recommended else models.Severity.REQUIRED
    if check_remote_urls:
        settings = services.ValidationSettings(
            rocrate_uri=str(crate_dir.resolve()),
            profile_identifier="ro-crate-1.2",
            requirement_severity=severity,
            skip_availability_check=False,
        )
        result = services.validate(settings)
    else:
        with _vendored_rocrate_1_2_context(), tempfile.TemporaryDirectory(
            prefix="rocrate-offline-cache-"
        ) as tmp_cache_dir:
            settings = services.ValidationSettings(
                rocrate_uri=str(crate_dir.resolve()),
                profile_identifier="ro-crate-1.2",
                requirement_severity=severity,
                skip_availability_check=True,
                offline=True,
                cache_path=Path(tmp_cache_dir) / "http_cache.sqlite",
            )
            result = services.validate(settings)

    required_issues = []
    recommended_issues = []
    for issue in result.get_issues():
        entry = {
            "severity": str(issue.severity.name),
            "check": str(issue.check.identifier),
            "message": str(issue.message),
        }
        if issue.severity == models.Severity.REQUIRED:
            required_issues.append(entry)
        elif issue.severity == models.Severity.RECOMMENDED:
            recommended_issues.append(entry)

    non_exempt_recommended = [
        i for i in recommended_issues if i["check"] not in EXEMPT_RECOMMENDED_CHECKS
    ]
    exempt_recommended = [
        i for i in recommended_issues if i["check"] in EXEMPT_RECOMMENDED_CHECKS
    ]

    summary = {
        "profile": "ro-crate-1.2",
        "offline_context_vendored": not check_remote_urls,
        "vendored_context_sha256": VENDORED_RO_CRATE_CONTEXT_SHA256 if not check_remote_urls else None,
        "required_issues": required_issues,
        "recommended_issues": non_exempt_recommended,
        "exempt_recommended_advisories": exempt_recommended,
        "passed_required": len(required_issues) == 0,
        "passed_recommended": len(required_issues) == 0 and len(non_exempt_recommended) == 0,
    }
    if required_issues:
        raise CrateValidationError(
            f"RO-Crate 1.2 REQUIRED validation failed ({len(required_issues)} issue(s)): {required_issues[:8]}",
            code="rocrate-validation-failed",
        )
    if strict_recommended and non_exempt_recommended:
        raise CrateValidationError(
            f"RO-Crate 1.2 RECOMMENDED validation failed ({len(non_exempt_recommended)} issue(s)): {non_exempt_recommended[:8]}",
            code="rocrate-validation-recommended-failed",
        )
    return summary


def _normalize_crate_permissions(crate_dir: Path) -> None:
    """Normalize staged POSIX permissions (0o755 dirs/scripts, 0o644 regular files, A2-16)."""
    root = crate_dir.resolve()
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            continue
        try:
            if p.is_dir():
                p.chmod(0o755)
            elif p.is_file():
                p.chmod(0o755 if p.suffix == ".sh" else 0o644)
        except OSError:
            pass


def zip_crate(crate_dir: Path, out_zip: Path | None = None) -> Path:
    """Package crate_dir into a deterministic RO-Crate .zip (fixed mtime & POSIX modes, A2-16)."""
    root = crate_dir.resolve()
    zip_path = (out_zip or (root.parent / f"{root.name}.zip")).resolve()
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_path.parent / f"{zip_path.name}.tmp"
    if tmp_zip.exists():
        tmp_zip.unlink()

    all_entries = sorted(root.rglob("*"))
    fixed_dt = (1980, 1, 1, 0, 0, 0)
    with zipfile.ZipFile(tmp_zip, "w", allowZip64=True) as zf:
        for p in all_entries:
            rel = p.relative_to(root).as_posix()
            if p.is_dir():
                if not any(p.iterdir()):
                    zi = zipfile.ZipInfo(rel.rstrip("/") + "/", date_time=fixed_dt)
                    zi.external_attr = (0o40755 << 16) | 0x10
                    zf.writestr(zi, b"", compress_type=zipfile.ZIP_STORED)
            elif p.is_file():
                comp = (
                    zipfile.ZIP_STORED
                    if p.suffix.lower() in PRECOMPRESSED_SUFFIXES
                    else zipfile.ZIP_DEFLATED
                )
                zi = zipfile.ZipInfo(rel, date_time=fixed_dt)
                zi.compress_type = comp
                mode = 0o100755 if p.suffix == ".sh" else 0o100644
                zi.external_attr = mode << 16
                zf.writestr(zi, p.read_bytes(), compress_type=comp)

    tmp_zip.replace(zip_path)
    return zip_path


def _write_seal_layer(
    *,
    crate_dir: Path,
    crate_version: str,
    crate_profile: str,
    date_published: str,
    author: AuthorMetadata,
    doi: str | None,
    payload_manifest: dict[str, Any],
    include_models: bool,
    model_records: list[dict[str, Any]],
    release_base_url: str,
    audits: list[ParsedAuditReport],
) -> dict[str, Any]:
    """Write ro-crate-metadata.json, ro-crate-preview.html, and crate_manifest.json."""
    metadata = _build_rocrate_metadata(
        crate_dir=crate_dir,
        crate_version=crate_version,
        crate_profile=crate_profile,
        date_published=date_published,
        author=author,
        doi=doi,
        payload_manifest=payload_manifest,
        include_models=include_models,
        model_records=model_records,
        release_base_url=release_base_url,
        audits=audits,
    )
    (crate_dir / "ro-crate-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    rescored_rows, rescored_ver = _collect_rescored_overview(crate_dir / "source" / "cft-lmbench")
    preview_html = render_preview_html(
        crate_version=crate_version,
        crate_profile=crate_profile,
        date_published=date_published,
        author=author,
        payload_manifest=payload_manifest,
        registered_audits=audits,
        results_overview=_collect_results_overview(crate_dir / "source" / "cft-lmbench"),
        rescored_overview=rescored_rows,
        rescored_version=rescored_ver,
    )
    (crate_dir / "ro-crate-preview.html").write_text(preview_html, encoding="utf-8", newline="\n")

    crate_manifest = build_crate_manifest(
        crate_dir,
        payload_manifest=payload_manifest,
        registered_audits=[a.rel_posix for a in audits],
    )
    write_crate_manifest(crate_dir, crate_manifest)
    return crate_manifest


def build_crate(
    *,
    out_dir: Path,
    repo_dir: Path = REPO_ROOT,
    cft_fp256_dir: Path | None = None,
    runs_dir: Path | None = None,
    model_archives: list[Path] | None = None,
    include_models: bool = False,
    make_zip: bool = False,
    crate_version: str = DEFAULT_CRATE_VERSION,
    date_published: str | None = None,
    author: AuthorMetadata = AuthorMetadata(),
    doi: str | None = None,
    release_base_url: str = DEFAULT_RELEASE_BASE_URL,
    allow_dirty: bool = False,
    extra_audits: list[Path] | None = None,
    strict_roc_validator: bool = True,
    skip_roc_validator: bool = False,
) -> dict[str, Any]:
    """Assemble, seal, and mechanically validate a cft-lmbench RO-Crate 1.2 directory (+ optional .zip)."""
    repo_abs = repo_dir.resolve()
    if not allow_dirty and _git_is_dirty(repo_abs):
        raise CrateError(
            f"Repository {repo_abs} has uncommitted changes. Commit first or pass --allow-dirty.",
            code="crate-dirty-repo",
        )

    fp256_src = (cft_fp256_dir.resolve() if cft_fp256_dir is not None else default_cft_fp256_dir())
    runs_src = (runs_dir.resolve() if runs_dir is not None else (repo_abs / "runs"))

    crate_profile = "full" if include_models else "audit"
    pub_date = date_published or dt.date.today().isoformat()
    out_abs = out_dir.resolve()
    if out_abs.exists():
        shutil.rmtree(out_abs)
    out_abs.mkdir(parents=True, exist_ok=True)

    # 1. Clean single-commit git snapshots of cft-lmbench and pinned cft-fp256
    cft_lmbench_commit = _shallow_clone_commit(repo_abs, out_abs / "source" / "cft-lmbench")
    cft_fp256_commit = _shallow_clone_commit(
        fp256_src, out_abs / "source" / "cft-fp256", expected_commit=CFT_FP256_COMMIT
    )
    with _no_bytecode():
        load_authority(out_abs / "source" / "cft-fp256")

    bm_manifest_path = (
        out_abs
        / "source"
        / "cft-lmbench"
        / "cft_lmbench"
        / "benchmark"
        / "benchmark_lmbench_v1_manifest.json"
    )
    benchmark_manifest_sha256 = sha256_file(bm_manifest_path) if bm_manifest_path.is_file() else None

    # 2. Compressed raw completions archive (deterministic tar.gz)
    evals_dst = out_abs / "artifacts" / "evals"
    evals_dst.mkdir(parents=True, exist_ok=True)
    eval_archive_info = _collect_runs_archive(runs_src, evals_dst / "completions-archive.tar.gz")
    (evals_dst / "archive_manifest.json").write_text(
        json.dumps(eval_archive_info, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 3. Latest complete passing verify/run.sh receipt matching cft_lmbench_commit (sanitized, A2-04/A2-08)
    latest_verify = _find_latest_passing_verify_run(repo_abs, expected_commit=cft_lmbench_commit)
    if latest_verify is not None:
        vr_dst = out_abs / "artifacts" / "verification" / "verify-run-receipt"
        vr_dst.mkdir(parents=True, exist_ok=True)
        for src_item in sorted(latest_verify.iterdir()):
            if not src_item.is_file():
                continue
            dst_item = vr_dst / src_item.name
            if src_item.suffix in (".log", ".jsonl", ".txt", ".json"):
                dst_item.write_text(
                    _sanitize_host_text(src_item.read_text(encoding="utf-8", errors="replace")),
                    encoding="utf-8",
                    newline="\n",
                )
            else:
                shutil.copy2(src_item, dst_item)

    # 4. Model metadata, SHA256SUMS.txt, and optional full-profile model/adapter tarballs
    models_dst = out_abs / "artifacts" / "models"
    models_dst.mkdir(parents=True, exist_ok=True)
    model_records: list[dict[str, Any]] = []
    for raw_m in sorted((model_archives or []), key=lambda p: p.name):
        src_m = raw_m.resolve()
        if not src_m.is_file():
            raise CrateArtifactMissingError(
                f"Model/adapter archive not found: {src_m}",
                code="crate-artifact-missing",
            )
        digest = sha256_file(src_m)
        size = src_m.stat().st_size
        model_records.append(
            {
                "filename": src_m.name,
                "sha256": digest,
                "bytes": size,
                "external_url": f"{release_base_url}/{src_m.name}",
            }
        )
        if include_models:
            shutil.copy2(src_m, models_dst / src_m.name)

    sum_lines = [
        f"{eval_archive_info['sha256']}  artifacts/evals/completions-archive.tar.gz",
    ]
    for rec in model_records:
        sum_lines.append(f"{rec['sha256']}  artifacts/models/{rec['filename']}")
    (models_dst / "SHA256SUMS.txt").write_text(
        "\n".join(sum_lines) + "\n", encoding="utf-8", newline="\n"
    )
    (models_dst / "models_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "release_base_url": release_base_url,
                "model_archives": model_records,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    # 5. Environment lockfiles (deterministic, no wall-clock timestamp)
    _collect_environment_lock(
        out_abs / "environment",
        date_published=pub_date,
        cft_lmbench_commit=cft_lmbench_commit,
    )

    # 6. Audits kit (`audits/` templates, schema, protocol, and any existing/extra reports)
    audits_src = repo_abs / "audits"
    audits_dst = out_abs / "audits"
    reports_dst = audits_dst / "reports"
    reports_dst.mkdir(parents=True, exist_ok=True)
    for fname in ("README.md", "AUDITOR_INSTRUCTIONS.md", "AUDIT_TEMPLATE.md", "audit_report.schema.json"):
        src_f = audits_src / fname
        if not src_f.is_file():
            raise CrateArtifactMissingError(
                f"Missing audit kit file: {src_f}", code="crate-artifact-missing"
            )
        shutil.copy2(src_f, audits_dst / fname)
    if (audits_src / "reports" / "README.md").is_file():
        shutil.copy2(audits_src / "reports" / "README.md", reports_dst / "README.md")
    else:
        (reports_dst / "README.md").write_text(
            "# Submitted Adversarial Audit Reports\n\nSave completed reports as `<audit_id>.audit.md`.\n",
            encoding="utf-8",
            newline="\n",
        )
    if (audits_src / "reports").is_dir():
        for r in sorted((audits_src / "reports").glob("*.audit.md")):
            shutil.copy2(r, reports_dst / r.name)
    for extra in extra_audits or []:
        shutil.copy2(extra, reports_dst / extra.name)

    # 7. Profile-invariant top-level REPRODUCE.md & executable validate.sh
    (out_abs / "REPRODUCE.md").write_text(
        _render_reproduce_md(
            crate_version=crate_version,
            cft_lmbench_commit=cft_lmbench_commit,
            cft_fp256_commit=cft_fp256_commit,
            benchmark_manifest_sha256=benchmark_manifest_sha256,
        ),
        encoding="utf-8",
        newline="\n",
    )
    val_sh = out_abs / "validate.sh"
    val_sh.write_text(_render_validate_sh(), encoding="utf-8", newline="\n")
    val_sh.chmod(0o755)

    # 8. Normalize POSIX permissions & run hygiene/secret scan BEFORE freezing Tier-1 payload manifest
    _normalize_crate_permissions(out_abs)
    scan_for_leaks(out_abs)

    # 9. Tier-1 immutable payload_manifest.json
    payload_manifest = build_payload_manifest(
        out_abs,
        crate_version=crate_version,
        crate_profile=crate_profile,
        cft_lmbench_commit=cft_lmbench_commit,
        cft_fp256_commit=cft_fp256_commit,
        benchmark_manifest_sha256=benchmark_manifest_sha256,
    )
    payload_manifest["metadata"] = {
        "date_published": pub_date,
        "author": {
            "name": author.name,
            "orcid": author.orcid,
            "emails": list(author.emails),
            "affiliation": author.affiliation,
        },
        "doi": doi,
        "include_models": include_models,
        "release_base_url": release_base_url,
        "model_records": model_records,
    }
    write_payload_manifest(out_abs, payload_manifest)

    # 10. Validate any submitted audit reports
    parsed_audits = [parse_and_validate_audit(p, out_abs) for p in discover_audit_reports(out_abs)]

    # 11. Write seal layer (ro-crate-metadata.json, ro-crate-preview.html, crate_manifest.json)
    crate_manifest = _write_seal_layer(
        crate_dir=out_abs,
        crate_version=crate_version,
        crate_profile=crate_profile,
        date_published=pub_date,
        author=author,
        doi=doi,
        payload_manifest=payload_manifest,
        include_models=include_models,
        model_records=model_records,
        release_base_url=release_base_url,
        audits=parsed_audits,
    )

    # 12. Full mechanical validation
    val = validate_crate(
        out_abs,
        strict_recommended=strict_roc_validator,
        skip_roc_validator=skip_roc_validator,
    )

    zip_path: Path | None = None
    if make_zip:
        zip_path = zip_crate(out_abs)

    return {
        "crate_dir": str(out_abs),
        "zip_path": str(zip_path) if zip_path else None,
        "crate_profile": crate_profile,
        "crate_version": crate_version,
        "cft_lmbench_commit": cft_lmbench_commit,
        "cft_fp256_commit": cft_fp256_commit,
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "payload_manifest_sha256": payload_manifest["payload_manifest_sha256"],
        "core_experiment_sha256": payload_manifest["core_experiment_sha256"],
        "crate_manifest_sha256": crate_manifest["crate_manifest_sha256"],
        "payload_file_count": payload_manifest["file_count"],
        "crate_file_count": crate_manifest["file_count"],
        "registered_audit_count": len(parsed_audits),
        "validation": val,
    }


def register_audits(
    crate_dir: Path,
    *,
    add_audits: list[Path] | None = None,
    make_zip: bool = False,
    doi: str | None = None,
    author_override: AuthorMetadata | None = None,
    date_published_override: str | None = None,
    allow_stale: bool = False,
    strict_roc_validator: bool = True,
    skip_roc_validator: bool = False,
) -> dict[str, Any]:
    """Validate and register `audits/reports/*.audit.md` without modifying immutable payload."""
    root = crate_dir.resolve()
    payload_manifest = load_payload_manifest(root)
    meta = payload_manifest.get("metadata", {})

    reports_dir = root / "audits" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    incoming_abs: list[Path] = []
    for src in add_audits or []:
        src_abs = src.resolve()
        if not src_abs.is_file():
            raise CrateArtifactMissingError(
                f"Audit report not found: {src_abs}", code="audit-file-missing"
            )
        incoming_abs.append(src_abs)

    # Validate existing + incoming reports BEFORE copying into reports_dir so failed registration never dirties crate.
    existing_reports = discover_audit_reports(root)
    candidate_paths: list[Path] = list(existing_reports)
    seen_names = {p.name for p in existing_reports}
    for src_abs in incoming_abs:
        if src_abs.name in seen_names:
            candidate_paths = [src_abs if p.name == src_abs.name else p for p in candidate_paths]
        else:
            candidate_paths.append(src_abs)
            seen_names.add(src_abs.name)

    parsed_pre = [parse_and_validate_audit(p, root, allow_stale=allow_stale) for p in candidate_paths]
    audit_ids = [a.audit_id for a in parsed_pre]
    if len(audit_ids) != len(set(audit_ids)):
        raise CrateError(
            f"Duplicate audit_id detected among submitted reports: {audit_ids}",
            code="audit-duplicate-id",
        )
    audit_slugs = [normalize_audit_slug(a.audit_id) for a in parsed_pre]
    if len(audit_slugs) != len(set(audit_slugs)):
        raise CrateError(
            f"Normalized audit_id slug collision among submitted reports: {audit_ids} -> {audit_slugs}",
            code="audit-duplicate-slug",
        )

    for src_abs in incoming_abs:
        dst = reports_dir / src_abs.name
        if src_abs != dst:
            shutil.copy2(src_abs, dst)

    scan_for_leaks(root)
    expected_payload = payload_manifest.get("files", {})
    for rel, finfo in sorted(expected_payload.items()):
        p = root / rel
        if not p.is_file():
            raise CrateError(f"Missing payload file: {rel}", code="crate-missing-file")
        if sha256_file(p) != finfo["sha256"]:
            raise CrateError(
                f"Payload file modified after freeze: {rel}",
                code="crate-manifest-mismatch",
            )

    parsed_audits = [
        parse_and_validate_audit(p, root, allow_stale=allow_stale)
        for p in discover_audit_reports(root)
    ]

    author_dict = meta.get("author", {})
    author = author_override or AuthorMetadata(
        name=author_dict.get("name", AuthorMetadata().name),
        orcid=author_dict.get("orcid", AuthorMetadata().orcid),
        emails=tuple(author_dict.get("emails", AuthorMetadata().emails)),
        affiliation=author_dict.get("affiliation"),
    )
    pub_date = date_published_override or meta.get("date_published", dt.date.today().isoformat())
    final_doi = doi if doi is not None else meta.get("doi")
    include_models = bool(meta.get("include_models", payload_manifest.get("crate_profile") == "full"))
    release_base_url = str(meta.get("release_base_url", DEFAULT_RELEASE_BASE_URL))
    model_records = list(meta.get("model_records", []))

    crate_manifest = _write_seal_layer(
        crate_dir=root,
        crate_version=payload_manifest["crate_version"],
        crate_profile=payload_manifest["crate_profile"],
        date_published=pub_date,
        author=author,
        doi=final_doi,
        payload_manifest=payload_manifest,
        include_models=include_models,
        model_records=model_records,
        release_base_url=release_base_url,
        audits=parsed_audits,
    )

    val = validate_crate(
        root,
        allow_stale_audits=allow_stale,
        strict_recommended=strict_roc_validator,
        skip_roc_validator=skip_roc_validator,
    )

    zip_path: Path | None = None
    if make_zip:
        zip_path = zip_crate(root)

    return {
        "crate_dir": str(root),
        "zip_path": str(zip_path) if zip_path else None,
        "payload_manifest_sha256": payload_manifest["payload_manifest_sha256"],
        "core_experiment_sha256": payload_manifest["core_experiment_sha256"],
        "crate_manifest_sha256": crate_manifest["crate_manifest_sha256"],
        "registered_audit_count": len(parsed_audits),
        "registered_audits": [
            {
                "audit_id": a.audit_id,
                "model_name": a.frontmatter["auditor"]["model_name"],
                "overall_verdict": a.overall_verdict,
                "file": a.rel_posix,
            }
            for a in parsed_audits
        ],
        "validation": val,
    }


def validate_crate(
    crate_dir: Path,
    *,
    allow_stale_audits: bool = False,
    strict_recommended: bool = True,
    skip_roc_validator: bool = False,
    check_remote_urls: bool = False,
) -> dict[str, Any]:
    """Run full mechanical verification of a sealed RO-Crate 1.2 directory."""
    root = crate_dir.resolve()
    leak_info = scan_for_leaks(root)
    manifest_info = verify_manifests(root)

    parsed_audits = [
        parse_and_validate_audit(p, root, allow_stale=allow_stale_audits)
        for p in discover_audit_reports(root)
    ]
    audit_slugs = [normalize_audit_slug(a.audit_id) for a in parsed_audits]
    if len(audit_slugs) != len(set(audit_slugs)):
        raise CrateValidationError(
            f"Normalized audit_id slug collision detected: {[a.audit_id for a in parsed_audits]}",
            code="audit-duplicate-slug",
        )

    # Verify packaged cft-fp256 authority pin & python/ tree integrity (A2-22)
    packaged_fp256 = root / "source" / "cft-fp256"
    if packaged_fp256.is_dir():
        with _no_bytecode():
            load_authority(packaged_fp256, require_exact_commit=True, require_clean_tree=True)

    # Verify archive_manifest.json matches completions-archive.tar.gz (A2-22)
    arc_manifest_p = root / "artifacts" / "evals" / "archive_manifest.json"
    arc_tar_p = root / "artifacts" / "evals" / "completions-archive.tar.gz"
    if arc_manifest_p.is_file() and arc_tar_p.is_file():
        arc_meta = json.loads(arc_manifest_p.read_text(encoding="utf-8"))
        actual_arc_sha = sha256_file(arc_tar_p)
        actual_arc_bytes = arc_tar_p.stat().st_size
        if arc_meta.get("sha256") != actual_arc_sha or int(arc_meta.get("bytes", -1)) != actual_arc_bytes:
            raise CrateValidationError(
                "artifacts/evals/archive_manifest.json disagrees with completions-archive.tar.gz",
                code="crate-archive-manifest-mismatch",
            )

    # Verify SHA256SUMS.txt matches every listed packaged file (A2-22)
    sums_p = root / "artifacts" / "models" / "SHA256SUMS.txt"
    if sums_p.is_file():
        for raw_ln in sums_p.read_text(encoding="utf-8").splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            parts = ln.split(None, 1)
            if len(parts) != 2:
                raise CrateValidationError(f"Malformed SHA256SUMS.txt line: {ln!r}", code="crate-sha256sums-invalid")
            exp_hex, rel_target = parts[0], parts[1].strip()
            target_p = root / rel_target
            if target_p.is_file():
                got_hex = sha256_file(target_p)
                if got_hex != exp_hex:
                    raise CrateValidationError(
                        f"SHA256SUMS.txt mismatch for {rel_target}: expected {exp_hex}, got {got_hex}",
                        code="crate-sha256sums-mismatch",
                    )

    meta_path = root / "ro-crate-metadata.json"
    if not meta_path.is_file():
        raise CrateValidationError(
            f"Missing ro-crate-metadata.json in {root}",
            code="rocrate-metadata-missing",
        )
    meta_json = json.loads(meta_path.read_text(encoding="utf-8"))
    graph_nodes = [n for n in meta_json.get("@graph", []) if isinstance(n, dict)]
    graph_by_id = {n.get("@id"): n for n in graph_nodes}
    graph_ids = set(graph_by_id)

    expected_pm_sha = str(manifest_info.get("payload_manifest_sha256", ""))
    for node_id in ("./", "payload_manifest.json"):
        node = graph_by_id.get(node_id)
        if node is not None and expected_pm_sha:
            desc = str(node.get("description", ""))
            m_sha = re.search(r"payload_manifest_sha256=([0-9a-f]{64})", desc)
            if m_sha is None or m_sha.group(1) != expected_pm_sha:
                raise CrateValidationError(
                    f"ro-crate-metadata.json {node_id} payload_manifest_sha256 mismatch: "
                    f"{m_sha.group(1) if m_sha else None!r} != {expected_pm_sha!r}",
                    code="rocrate-metadata-digest-mismatch",
                )

    for a in parsed_audits:
        slug = normalize_audit_slug(a.audit_id)
        if a.rel_posix not in graph_ids or f"#review-{slug}" not in graph_ids:
            raise CrateValidationError(
                f"Audit report {a.rel_posix} exists on disk but is not registered in ro-crate-metadata.json. "
                "Run `python -m cft_lmbench.rocrate register-audits`.",
                code="audit-unregistered",
            )

    roc_result: dict[str, Any]
    if skip_roc_validator:
        roc_result = {"skipped": True}
    else:
        roc_result = run_roc_validator(
            root,
            strict_recommended=strict_recommended,
            check_remote_urls=check_remote_urls,
        )

    return {
        "ok": True,
        "crate_dir": str(root),
        "leak_scan": leak_info,
        "manifests": manifest_info,
        "audits_verified": [
            {
                "audit_id": a.audit_id,
                "model_name": a.frontmatter["auditor"]["model_name"],
                "overall_verdict": a.overall_verdict,
                "file": a.rel_posix,
            }
            for a in parsed_audits
        ],
        "roc_validator": roc_result,
    }
