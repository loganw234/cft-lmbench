"""Two-tier cryptographic manifests and secret-leak scanning for cft-lmbench RO-Crate 1.2.

Tier 1 (`payload_manifest.json` -> `payload_manifest_sha256` & `core_experiment_sha256`):
  Hashes every immutable experimental payload file (source, benchmark manifests, archived
  completions/results, verification receipts, environment, REPRODUCE.md, audit templates/schema),
  excluding seal-layer files (`audits/reports/*.audit.md`, `ro-crate-metadata.json`,
  `ro-crate-preview.html`, `payload_manifest.json`, `crate_manifest.json`) and volatile
  `.git/index` stat caches of the two packaged repos.
  `core_experiment_sha256` is profile-invariant across `audit` and `full` crates built from the
  same commit (excluding `.git/` internals and large `artifacts/models/*.tar.gz` bundles, while
  including `artifacts/models/SHA256SUMS.txt` that cryptographically binds external weight archives).

Tier 2 (`crate_manifest.json` -> `crate_manifest_sha256`):
  Hashes every file in the sealed crate (including registered audit reports,
  `ro-crate-metadata.json`, `ro-crate-preview.html`, and `payload_manifest.json`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import tarfile
from typing import Any

from .schema import CrateIntegrityError, CrateSecretLeakError

SEAL_LAYER_TOP_FILES: frozenset[str] = frozenset(
    {
        "ro-crate-metadata.json",
        "ro-crate-preview.html",
        "payload_manifest.json",
        "crate_manifest.json",
    }
)

FORBIDDEN_FILENAMES: frozenset[str] = frozenset(
    {
        ".env",
        ".deepseek.env",
        ".runpod.env",
        ".opencode.env",
        "id_rsa",
        "id_ed25519",
    }
)

FORBIDDEN_SUFFIXES: tuple[str, ...] = (".env", ".pem", ".key")
FORBIDDEN_DIRS: frozenset[str] = frozenset(
    {"__pycache__", ".pytest_cache", "unsloth_compiled_cache"}
)

SECRET_CONTENT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openai_or_deepseek_key", re.compile(r"\bsk-[A-Za-z0-9]{20,}\b")),
    ("runpod_key", re.compile(r"\brpa_[A-Za-z0-9]{20,}\b")),
    ("github_pat", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{24,}\b")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{24,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("private_key_header", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
)

TEXT_SCAN_SUFFIXES: frozenset[str] = frozenset(
    {
        ".py", ".sh", ".md", ".txt", ".json", ".jsonl", ".yaml", ".yml",
        ".toml", ".cfg", ".ini", ".html", ".jinja", ".cftl", ".cfta", ".log",
    }
)

TAR_SCAN_MAX_ARCHIVE_BYTES = 256 * 1024 * 1024
TAR_SCAN_MAX_MEMBER_BYTES = 8 * 1024 * 1024

VOLATILE_GIT_STAT_CACHES: frozenset[str] = frozenset(
    {
        "source/cft-lmbench/.git/index",
        "source/cft-fp256/.git/index",
    }
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def canonical_digest(file_hashes: dict[str, str]) -> str:
    payload = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def is_volatile_git_stat_cache(rel_posix: str) -> bool:
    """Return True ONLY for the two packaged repos' `.git/index` stat caches."""
    return rel_posix in VOLATILE_GIT_STAT_CACHES


def is_seal_layer_path(rel_posix: str) -> bool:
    if rel_posix in SEAL_LAYER_TOP_FILES:
        return True
    if rel_posix.startswith("audits/reports/") and rel_posix.endswith(".audit.md"):
        if "/" not in rel_posix[len("audits/reports/") :]:
            return True
    return False


def is_model_archive_path(rel_posix: str) -> bool:
    return rel_posix.startswith("artifacts/models/") and (
        rel_posix.endswith(".tar.gz") or rel_posix.endswith(".tgz")
    )


def is_core_experiment_path(rel_posix: str) -> bool:
    """Return True for profile-invariant, git-independent experiment payload files."""
    if is_seal_layer_path(rel_posix):
        return False
    if is_model_archive_path(rel_posix):
        return False
    if ".git" in rel_posix.split("/"):
        return False
    return True


def _iter_crate_files(crate_dir: Path) -> list[tuple[str, Path]]:
    root = crate_dir.resolve()
    items = [(p.relative_to(root).as_posix(), p) for p in root.rglob("*") if p.is_file()]
    items.sort(key=lambda pair: pair[0])
    return items


def _scan_text_for_secrets(text: str, rel: str) -> None:
    for label, pat in SECRET_CONTENT_PATTERNS:
        if pat.search(text):
            raise CrateSecretLeakError(
                f"Potential secret ({label}) detected in crate file: {rel}",
                code="crate-secret-leak",
            )


def _is_forbidden_member_name(name: str) -> bool:
    base = Path(name).name
    return base in FORBIDDEN_FILENAMES or any(base.endswith(sfx) for sfx in FORBIDDEN_SUFFIXES)


def scan_for_leaks(crate_dir: Path) -> list[str]:
    """Refuse secret files, API key literals, or build caches inside the crate (including tarballs)."""
    root = crate_dir.resolve()
    checked = 0
    tar_members_checked = 0
    skipped_large_tars = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        if p.is_dir():
            if p.name in FORBIDDEN_DIRS:
                raise CrateSecretLeakError(
                    f"Forbidden cache directory found in crate: {rel}",
                    code="crate-cache-leak",
                )
            continue

        if _is_forbidden_member_name(p.name):
            raise CrateSecretLeakError(
                f"Forbidden secret/env file found in crate: {rel}",
                code="crate-secret-leak",
            )
        if ".git" in parts:
            continue

        lower_name = p.name.lower()
        if lower_name.endswith(".tar.gz") or lower_name.endswith(".tgz"):
            if p.stat().st_size > TAR_SCAN_MAX_ARCHIVE_BYTES:
                skipped_large_tars += 1
                continue
            try:
                with tarfile.open(p, "r:gz") as tf:
                    for member in tf.getmembers():
                        mrel = f"{rel}!{member.name}"
                        if any(part in FORBIDDEN_DIRS for part in Path(member.name).parts):
                            raise CrateSecretLeakError(
                                f"Forbidden cache directory found inside tarball: {mrel}",
                                code="crate-cache-leak",
                            )
                        if not member.isfile():
                            continue
                        if _is_forbidden_member_name(member.name):
                            raise CrateSecretLeakError(
                                f"Forbidden secret/env file found inside tarball: {mrel}",
                                code="crate-secret-leak",
                            )
                        if (
                            Path(member.name).suffix.lower() in TEXT_SCAN_SUFFIXES
                            and member.size <= TAR_SCAN_MAX_MEMBER_BYTES
                        ):
                            fh = tf.extractfile(member)
                            if fh is None:
                                continue
                            tar_members_checked += 1
                            _scan_text_for_secrets(fh.read().decode("utf-8", errors="ignore"), mrel)
            except CrateSecretLeakError:
                raise
            except (tarfile.TarError, OSError):
                continue
            continue

        if p.suffix.lower() in TEXT_SCAN_SUFFIXES and p.stat().st_size <= 4 * 1024 * 1024:
            checked += 1
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            _scan_text_for_secrets(text, rel)
    return [
        f"scanned_text_files={checked}",
        f"scanned_tar_members={tar_members_checked}",
        f"skipped_large_tarballs={skipped_large_tars}",
    ]


def build_payload_manifest(
    crate_dir: Path,
    *,
    crate_version: str,
    crate_profile: str,
    cft_lmbench_commit: str,
    cft_fp256_commit: str,
    benchmark_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Compute immutable Tier-1 payload manifest covering all non-seal-layer files."""
    files_meta: dict[str, dict[str, Any]] = {}
    digest_map: dict[str, str] = {}
    core_digest_map: dict[str, str] = {}
    total_bytes = 0

    for rel, path in _iter_crate_files(crate_dir):
        if is_seal_layer_path(rel) or is_volatile_git_stat_cache(rel):
            continue
        digest = sha256_file(path)
        size = path.stat().st_size
        files_meta[rel] = {"sha256": digest, "bytes": size}
        digest_map[rel] = digest
        if is_core_experiment_path(rel):
            core_digest_map[rel] = digest
        total_bytes += size

    return {
        "schema_version": 1,
        "manifest_type": "payload",
        "crate_name": "cft-lmbench",
        "crate_version": crate_version,
        "crate_profile": crate_profile,
        "cft_lmbench_commit": cft_lmbench_commit,
        "cft_fp256_commit": cft_fp256_commit,
        "benchmark_manifest_sha256": benchmark_manifest_sha256,
        "file_count": len(files_meta),
        "core_file_count": len(core_digest_map),
        "total_bytes": total_bytes,
        "payload_manifest_sha256": canonical_digest(digest_map),
        "core_experiment_sha256": canonical_digest(core_digest_map),
        "files": files_meta,
    }


def write_payload_manifest(crate_dir: Path, manifest: dict[str, Any]) -> Path:
    out = crate_dir / "payload_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out


def build_crate_manifest(
    crate_dir: Path,
    *,
    payload_manifest: dict[str, Any],
    registered_audits: list[str],
) -> dict[str, Any]:
    """Compute Tier-2 final sealed manifest covering every file except crate_manifest.json."""
    files_meta: dict[str, dict[str, Any]] = {}
    digest_map: dict[str, str] = {}
    total_bytes = 0

    for rel, path in _iter_crate_files(crate_dir):
        if rel == "crate_manifest.json" or is_volatile_git_stat_cache(rel):
            continue
        digest = sha256_file(path)
        size = path.stat().st_size
        files_meta[rel] = {"sha256": digest, "bytes": size}
        digest_map[rel] = digest
        total_bytes += size

    return {
        "schema_version": 1,
        "manifest_type": "crate_seal",
        "crate_name": payload_manifest["crate_name"],
        "crate_version": payload_manifest["crate_version"],
        "crate_profile": payload_manifest["crate_profile"],
        "cft_lmbench_commit": payload_manifest["cft_lmbench_commit"],
        "cft_fp256_commit": payload_manifest["cft_fp256_commit"],
        "benchmark_manifest_sha256": payload_manifest.get("benchmark_manifest_sha256"),
        "payload_manifest_sha256": payload_manifest["payload_manifest_sha256"],
        "core_experiment_sha256": payload_manifest["core_experiment_sha256"],
        "registered_audit_count": len(registered_audits),
        "registered_audits": list(registered_audits),
        "file_count": len(files_meta),
        "total_bytes": total_bytes,
        "crate_manifest_sha256": canonical_digest(digest_map),
        "files": files_meta,
    }


def write_crate_manifest(crate_dir: Path, manifest: dict[str, Any]) -> Path:
    out = crate_dir / "crate_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return out


def load_payload_manifest(crate_dir: Path) -> dict[str, Any]:
    path = crate_dir / "payload_manifest.json"
    if not path.is_file():
        raise CrateIntegrityError(
            f"Missing payload_manifest.json in {crate_dir}",
            code="crate-manifest-missing",
        )
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifests(crate_dir: Path) -> dict[str, Any]:
    """Verify both payload_manifest.json and crate_manifest.json byte-for-byte."""
    root = crate_dir.resolve()
    payload_path = root / "payload_manifest.json"
    crate_path = root / "crate_manifest.json"

    if not payload_path.is_file():
        raise CrateIntegrityError(f"Missing payload_manifest.json in {root}", code="crate-manifest-missing")
    if not crate_path.is_file():
        raise CrateIntegrityError(f"Missing crate_manifest.json in {root}", code="crate-manifest-missing")

    payload_m = json.loads(payload_path.read_text(encoding="utf-8"))
    crate_m = json.loads(crate_path.read_text(encoding="utf-8"))

    # 1. Verify Tier-1 payload manifest
    actual_payload_files = {
        rel: p
        for rel, p in _iter_crate_files(root)
        if not is_seal_layer_path(rel) and not is_volatile_git_stat_cache(rel)
    }
    expected_payload = payload_m.get("files", {})
    missing_payload = sorted(set(expected_payload) - set(actual_payload_files))
    extra_payload = sorted(set(actual_payload_files) - set(expected_payload))
    if missing_payload:
        raise CrateIntegrityError(f"Missing payload file(s): {missing_payload[:5]}", code="crate-missing-file")
    if extra_payload:
        raise CrateIntegrityError(
            f"Untracked payload file(s) not in payload_manifest.json: {extra_payload[:5]}",
            code="crate-untracked-file",
        )

    recomputed_payload_hashes: dict[str, str] = {}
    recomputed_core_hashes: dict[str, str] = {}
    for rel, meta in sorted(expected_payload.items()):
        actual_hash = sha256_file(actual_payload_files[rel])
        if actual_hash != meta["sha256"]:
            raise CrateIntegrityError(
                f"Payload SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual_hash}",
                code="crate-manifest-mismatch",
            )
        recomputed_payload_hashes[rel] = actual_hash
        if is_core_experiment_path(rel):
            recomputed_core_hashes[rel] = actual_hash

    recomputed_payload_digest = canonical_digest(recomputed_payload_hashes)
    if recomputed_payload_digest != payload_m.get("payload_manifest_sha256"):
        raise CrateIntegrityError(
            "payload_manifest_sha256 digest does not match files table",
            code="crate-manifest-mismatch",
        )
    recomputed_core_digest = canonical_digest(recomputed_core_hashes)
    if "core_experiment_sha256" in payload_m and recomputed_core_digest != payload_m["core_experiment_sha256"]:
        raise CrateIntegrityError(
            "core_experiment_sha256 digest does not match core files table",
            code="crate-manifest-mismatch",
        )

    # 2. Verify Tier-2 crate seal manifest
    actual_all_files = {
        rel: p
        for rel, p in _iter_crate_files(root)
        if rel != "crate_manifest.json" and not is_volatile_git_stat_cache(rel)
    }
    expected_all = crate_m.get("files", {})
    missing_all = sorted(set(expected_all) - set(actual_all_files))
    extra_all = sorted(set(actual_all_files) - set(expected_all))
    if missing_all:
        raise CrateIntegrityError(f"Missing sealed crate file(s): {missing_all[:5]}", code="crate-missing-file")
    if extra_all:
        raise CrateIntegrityError(
            f"Untracked file(s) not in crate_manifest.json: {extra_all[:5]}",
            code="crate-untracked-file",
        )

    recomputed_all_hashes: dict[str, str] = {}
    for rel, meta in sorted(expected_all.items()):
        actual_hash = sha256_file(actual_all_files[rel])
        if actual_hash != meta["sha256"]:
            raise CrateIntegrityError(
                f"Crate SHA-256 mismatch for {rel}: expected {meta['sha256']}, got {actual_hash}",
                code="crate-manifest-mismatch",
            )
        recomputed_all_hashes[rel] = actual_hash

    recomputed_crate_digest = canonical_digest(recomputed_all_hashes)
    if recomputed_crate_digest != crate_m.get("crate_manifest_sha256"):
        raise CrateIntegrityError(
            "crate_manifest_sha256 digest does not match files table",
            code="crate-manifest-mismatch",
        )
    if crate_m.get("payload_manifest_sha256") != recomputed_payload_digest:
        raise CrateIntegrityError(
            "crate_manifest.json payload_manifest_sha256 disagrees with payload_manifest.json",
            code="crate-manifest-mismatch",
        )

    return {
        "payload_file_count": len(recomputed_payload_hashes),
        "payload_manifest_sha256": recomputed_payload_digest,
        "core_experiment_sha256": recomputed_core_digest,
        "crate_file_count": len(recomputed_all_hashes),
        "crate_manifest_sha256": recomputed_crate_digest,
        "registered_audit_count": crate_m.get("registered_audit_count", 0),
    }
