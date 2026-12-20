"""Frontier-model audit report parser, validator, and RO-Crate 1.2 Review entity generator.

Validates single-file YAML-frontmatter + Markdown audit reports (`*.audit.md`) against:
  1. `audits/audit_report.schema.json` (JSON Schema Draft 2020-12)
  2. Strict no-duplicate-key YAML parsing
  3. Zero unfilled `<REPLACE...` template placeholders
  4. All 8 mandatory Markdown H2 headings with substantive body text
  5. All 8 canonical claim IDs (`C-01`..`C-08`) present without duplicates
  6. Every cited `evidence_paths` entry resolves inside the crate (no `..` escapes)
  7. Exact cryptographic binding to `payload_manifest_sha256`, `core_experiment_sha256`,
     `cft_lmbench_commit`, `cft_fp256_commit`, and `benchmark_manifest_sha256`
  8. Internal consistency (no `PASS` with open CRITICAL/MAJOR findings; no mechanical check
     marked `PASS` if `had_shell_access` is false)
"""

from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import json
from pathlib import Path
import re
from typing import Any

from .manifest import load_payload_manifest, sha256_file
from .schema import (
    AuditEvidenceRefError,
    AuditFrontmatterError,
    AuditPayloadDriftError,
    AuditPlaceholderError,
    AuditSchemaError,
    AuditSectionError,
    DEFAULT_REPO_URL,
    MANDATORY_AUDIT_SECTIONS,
    MANDATORY_CLAIM_IDS,
    VERDICT_RATING_MAP,
)

PROVIDER_URLS: dict[str, str] = {
    "anthropic": "https://www.anthropic.com/",
    "openai": "https://openai.com/",
    "google": "https://deepmind.google/",
    "deepseek": "https://www.deepseek.com/",
    "xai": "https://x.ai/",
    "meta": "https://ai.meta.com/",
    "alibaba": "https://qwenlm.github.io/",
    "z.ai": "https://z.ai/",
    "mistral": "https://mistral.ai/",
}

PLACEHOLDER_RE = re.compile(
    r"<REPLACE\b[^>]*>|<REPLACE_[A-Z0-9_]+|\bREPLACE_[A-Z0-9_]+|\bREPLACE\s+WITH\b",
    re.IGNORECASE,
)
FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n(.*)\Z", re.DOTALL)


def _load_yaml_no_duplicate_keys(fm_raw: str, yaml_mod: Any) -> Any:
    """Parse YAML frontmatter strictly refusing duplicate mapping keys."""

    class _NoDupSafeLoader(yaml_mod.SafeLoader):
        pass

    def _construct_mapping(loader: Any, node: Any, deep: bool = False) -> dict[Any, Any]:
        mapping: dict[Any, Any] = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in mapping:
                raise AuditFrontmatterError(
                    f"duplicate YAML key {key!r} in audit frontmatter",
                    code="audit-frontmatter-duplicate-key",
                )
            mapping[key] = loader.construct_object(value_node, deep=deep)
        return mapping

    _NoDupSafeLoader.add_constructor(
        yaml_mod.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
        _construct_mapping,
    )
    return yaml_mod.load(fm_raw, Loader=_NoDupSafeLoader)


@dataclass(frozen=True)
class ParsedAuditReport:
    path: Path
    rel_posix: str
    sha256: str
    size_bytes: int
    frontmatter: dict[str, Any]
    body_markdown: str
    section_texts: dict[str, str]

    @property
    def audit_id(self) -> str:
        return str(self.frontmatter["audit_id"])

    @property
    def overall_verdict(self) -> str:
        return str(self.frontmatter["overall_verdict"])

    @property
    def severity_counts(self) -> dict[str, int]:
        counts = {"CRITICAL": 0, "MAJOR": 0, "MODERATE": 0, "MINOR": 0, "INFO": 0}
        for f in self.frontmatter.get("findings", []):
            sev = str(f.get("severity", "INFO"))
            counts[sev] = counts.get(sev, 0) + 1
        return counts


def _normalize_yaml_scalars(obj: Any) -> Any:
    if isinstance(obj, (dt.datetime, dt.date)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): _normalize_yaml_scalars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_normalize_yaml_scalars(v) for v in obj]
    return obj


def _find_placeholders(obj: Any, path_prefix: str = "") -> list[str]:
    hits: list[str] = []
    if isinstance(obj, str):
        if PLACEHOLDER_RE.search(obj):
            hits.append(path_prefix or "<body_or_value>")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{path_prefix}.{k}" if path_prefix else str(k)
            hits.extend(_find_placeholders(v, nxt))
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            hits.extend(_find_placeholders(v, f"{path_prefix}[{idx}]"))
    return hits


def _parse_markdown_sections(body: str) -> dict[str, str]:
    sections: dict[str, str] = {}
    current_heading: str | None = None
    buf: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("## "):
            if current_heading is not None:
                sections[current_heading] = "\n".join(buf).strip()
            current_heading = stripped
            buf = []
        elif current_heading is not None:
            buf.append(line)
    if current_heading is not None:
        sections[current_heading] = "\n".join(buf).strip()
    return sections


def load_audit_schema(crate_dir: Path | None = None) -> dict[str, Any]:
    candidates: list[Path] = []
    if crate_dir is not None:
        candidates.append(crate_dir / "audits" / "audit_report.schema.json")
        candidates.append(crate_dir / "source" / "cft-lmbench" / "audits" / "audit_report.schema.json")
    candidates.append(Path(__file__).resolve().parents[2] / "audits" / "audit_report.schema.json")
    for p in candidates:
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
    raise AuditSchemaError(
        f"audit_report.schema.json not found in any of {[str(c) for c in candidates]}",
        code="audit-schema-missing",
    )


def parse_and_validate_audit(
    audit_path: Path,
    crate_dir: Path,
    *,
    allow_stale: bool = False,
) -> ParsedAuditReport:
    """Parse and strictly validate a single `*.audit.md` report against the crate."""
    try:
        import yaml
    except ImportError as exc:
        raise AuditSchemaError(
            "PyYAML is required to parse audit report YAML frontmatter (`pip install pyyaml`).",
            code="audit-dependency-missing",
        ) from exc
    try:
        import jsonschema
    except ImportError as exc:
        raise AuditSchemaError(
            "jsonschema is required to validate audit reports (`pip install jsonschema`).",
            code="audit-dependency-missing",
        ) from exc

    crate_root = crate_dir.resolve()
    report_abs = audit_path.resolve()
    if not report_abs.is_file():
        raise AuditFrontmatterError(f"Audit report file not found: {report_abs}", code="audit-file-missing")

    raw = report_abs.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(raw)
    if not match:
        raise AuditFrontmatterError(
            f"{report_abs.name}: missing YAML frontmatter delimited by leading '---' ... '---'.",
            code="audit-frontmatter-missing",
        )

    fm_raw, body = match.group(1), match.group(2)
    try:
        loaded = _load_yaml_no_duplicate_keys(fm_raw, yaml)
    except AuditFrontmatterError:
        raise
    except Exception as exc:
        raise AuditFrontmatterError(f"{report_abs.name}: invalid YAML frontmatter: {exc}", code="audit-frontmatter-invalid") from exc

    if not isinstance(loaded, dict):
        raise AuditFrontmatterError(f"{report_abs.name}: YAML frontmatter must be a mapping.", code="audit-frontmatter-invalid")

    fm = _normalize_yaml_scalars(loaded)

    # 1. Zero unfilled placeholders
    fm_ph = _find_placeholders(fm)
    if fm_ph:
        raise AuditPlaceholderError(
            f"{report_abs.name}: unfilled placeholder(s) in frontmatter: {fm_ph[:5]}",
            code="audit-placeholder-unfilled",
        )
    if PLACEHOLDER_RE.search(body):
        raise AuditPlaceholderError(
            f"{report_abs.name}: unfilled `<REPLACE...>` placeholder remains in Markdown body.",
            code="audit-placeholder-unfilled",
        )

    # 2. JSON Schema Draft 2020-12
    schema = load_audit_schema(crate_root)
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(fm), key=lambda e: list(e.path))
    if errors:
        e0 = errors[0]
        loc = ".".join(str(x) for x in e0.path) or "<root>"
        raise AuditSchemaError(
            f"{report_abs.name}: schema violation at {loc}: {e0.message}",
            code="audit-schema-invalid",
        )

    # 3. Mandatory Markdown H2 sections with substantive body text
    sections = _parse_markdown_sections(body)
    for heading in MANDATORY_AUDIT_SECTIONS:
        if heading not in sections:
            raise AuditSectionError(
                f"{report_abs.name}: missing mandatory Markdown section {heading!r}",
                code="audit-missing-section",
            )
        if len(sections[heading].strip()) < 20:
            raise AuditSectionError(
                f"{report_abs.name}: section {heading!r} is empty or too short (< 20 chars).",
                code="audit-section-empty",
            )

    # 4. All mandatory claim IDs present without duplicates
    claims = fm["claim_verifications"]
    claim_ids = [str(c["claim_id"]) for c in claims]
    if len(claim_ids) != len(set(claim_ids)):
        raise AuditSchemaError(f"{report_abs.name}: duplicate claim_id in claim_verifications", code="audit-duplicate-claim")
    missing_claims = [cid for cid in MANDATORY_CLAIM_IDS if cid not in claim_ids]
    if missing_claims:
        raise AuditSchemaError(f"{report_abs.name}: missing mandatory claim_id(s): {missing_claims}", code="audit-missing-claim")

    # 5. Evidence path resolution inside crate_root
    all_ev_paths: list[str] = []
    for c in claims:
        all_ev_paths.extend(c.get("evidence_paths", []))
    for f in fm.get("findings", []):
        all_ev_paths.extend(f.get("evidence_paths", []))
    for ev in all_ev_paths:
        ev_path = Path(ev)
        if ev_path.is_absolute() or ".." in ev_path.parts:
            raise AuditEvidenceRefError(
                f"{report_abs.name}: illegal evidence path outside crate: {ev!r}",
                code="audit-broken-evidence-ref",
            )
        resolved = (crate_root / ev_path).resolve()
        try:
            resolved.relative_to(crate_root)
        except ValueError as exc:
            raise AuditEvidenceRefError(
                f"{report_abs.name}: evidence path escapes crate root: {ev!r}",
                code="audit-broken-evidence-ref",
            ) from exc
        if not resolved.exists():
            raise AuditEvidenceRefError(
                f"{report_abs.name}: cited evidence_path does not exist inside crate: {ev!r}",
                code="audit-broken-evidence-ref",
            )

    # 6. Cryptographic binding against payload_manifest.json (strict core + same-profile payload, A2-07)
    pm = load_payload_manifest(crate_root)
    tgt = fm["target"]
    if not allow_stale:
        exp_payload = pm["payload_manifest_sha256"]
        exp_core = pm["core_experiment_sha256"]
        if tgt["audited_core_sha256"] != exp_core:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: audited_core_sha256 ({tgt['audited_core_sha256'][:12]}) "
                f"does not match crate core_experiment_sha256 ({exp_core[:12]}).",
                code="audit-payload-drift",
            )
        audited_profile = str(fm["auditor"]["execution_capabilities"].get("crate_profile_audited", ""))
        if audited_profile == str(pm.get("crate_profile", "")) and tgt["audited_payload_sha256"] != exp_payload:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: audited_payload_sha256 ({tgt['audited_payload_sha256'][:12]}) "
                f"does not match same-profile ({audited_profile}) payload_manifest_sha256 ({exp_payload[:12]}).",
                code="audit-payload-drift",
            )
        if tgt["cft_lmbench_commit"] != pm["cft_lmbench_commit"]:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: cft_lmbench_commit mismatch ({tgt['cft_lmbench_commit']} != {pm['cft_lmbench_commit']})",
                code="audit-payload-drift",
            )
        if tgt["cft_fp256_commit"] != pm["cft_fp256_commit"]:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: cft_fp256_commit mismatch ({tgt['cft_fp256_commit']} != {pm['cft_fp256_commit']})",
                code="audit-payload-drift",
            )
        if pm.get("benchmark_manifest_sha256") and tgt["benchmark_manifest_sha256"] != pm["benchmark_manifest_sha256"]:
            raise AuditPayloadDriftError(
                f"{report_abs.name}: benchmark_manifest_sha256 mismatch",
                code="audit-payload-drift",
            )

    # 7. Internal consistency checks
    verdict = str(fm["overall_verdict"])
    open_high = [
        f["finding_id"]
        for f in fm.get("findings", [])
        if f.get("status") == "OPEN" and f.get("severity") in ("CRITICAL", "MAJOR")
    ]
    if verdict in ("PASS", "PASS_WITH_CAVEATS") and open_high:
        raise AuditSchemaError(
            f"{report_abs.name}: overall_verdict={verdict} contradicts open CRITICAL/MAJOR finding(s): {open_high}",
            code="audit-verdict-inconsistent",
        )
    if not fm["auditor"]["execution_capabilities"]["had_shell_access"]:
        bad_mc = [m["check_id"] for m in fm["mechanical_checks"] if m["status"] in ("PASS", "FAIL")]
        if bad_mc:
            raise AuditSchemaError(
                f"{report_abs.name}: mechanical_checks {bad_mc} marked PASS/FAIL with had_shell_access=false",
                code="audit-capability-inconsistent",
            )
        repro_v = str(fm.get("reproducibility_verdict", ""))
        if repro_v in ("REPRODUCED_OFFLINE", "REPRODUCED_PARTIAL"):
            raise AuditSchemaError(
                f"{report_abs.name}: reproducibility_verdict={repro_v} requires had_shell_access=true",
                code="audit-capability-inconsistent",
            )
        bad_claims = [
            c["claim_id"] for c in claims if c.get("verification_method") == "MECHANICAL_RECOMPUTATION"
        ]
        if bad_claims:
            raise AuditSchemaError(
                f"{report_abs.name}: claim(s) {bad_claims} cite MECHANICAL_RECOMPUTATION with had_shell_access=false",
                code="audit-capability-inconsistent",
            )

    try:
        rel_posix = report_abs.relative_to(crate_root).as_posix()
    except ValueError:
        rel_posix = f"audits/reports/{report_abs.name}"

    return ParsedAuditReport(
        path=report_abs,
        rel_posix=rel_posix,
        sha256=sha256_file(report_abs),
        size_bytes=report_abs.stat().st_size,
        frontmatter=fm,
        body_markdown=body,
        section_texts=sections,
    )


def discover_audit_reports(crate_dir: Path) -> list[Path]:
    reports_dir = crate_dir / "audits" / "reports"
    if not reports_dir.is_dir():
        return []
    return sorted(p for p in reports_dir.iterdir() if p.is_file() and p.name.endswith(".audit.md"))


def normalize_audit_slug(audit_id: str) -> str:
    """Normalize an audit_id to its canonical RO-Crate JSON-LD entity slug."""
    return re.sub(r"[^a-z0-9]+", "-", audit_id.lower()).strip("-")


def build_audit_jsonld_entities(parsed: ParsedAuditReport) -> tuple[list[dict[str, Any]], list[str]]:
    """Generate RO-Crate 1.2 JSON-LD entities (Review, Rating, SoftwareApplication, Organization, File)."""
    fm = parsed.frontmatter
    aud = fm["auditor"]
    slug = normalize_audit_slug(parsed.audit_id)
    provider_slug = re.sub(r"[^a-z0-9]+", "-", aud["provider"].lower()).strip("-")

    org_id = PROVIDER_URLS.get(aud["provider"].lower(), f"#org-{provider_slug}")
    agent_id = f"#auditor-{slug}"
    rating_id = f"#rating-{slug}"
    review_id = f"#review-{slug}"
    rating_val, rating_desc = VERDICT_RATING_MAP[parsed.overall_verdict]

    org_url = org_id if org_id.startswith(("http://", "https://")) else DEFAULT_REPO_URL
    entities: list[dict[str, Any]] = [
        {
            "@id": org_id,
            "@type": "Organization",
            "name": aud["provider"],
            "url": org_url,
        },
        {
            "@id": agent_id,
            "@type": "SoftwareApplication",
            "name": aud["model_name"],
            "version": aud["model_id"],
            "softwareVersion": aud["model_id"],
            "url": org_url,
            "creator": {"@id": org_id},
            "applicationCategory": "AI Frontier Model Auditor",
            "description": f"Harness: {aud['harness']}; reasoning_effort: {aud.get('reasoning_effort')}",
        },
        {
            "@id": rating_id,
            "@type": "Rating",
            "ratingValue": rating_val,
            "bestRating": 4,
            "worstRating": 1,
            "name": parsed.overall_verdict,
            "description": rating_desc,
        },
        {
            "@id": review_id,
            "@type": "Review",
            "name": f"Adversarial Scientific Audit ({parsed.audit_id}) by {aud['model_name']}",
            "author": {"@id": agent_id},
            "datePublished": str(fm["audit_date"]),
            "itemReviewed": {"@id": "./"},
            "reviewRating": {"@id": rating_id},
            "subjectOf": {"@id": parsed.rel_posix},
            "reviewBody": (
                f"Verdict: {parsed.overall_verdict} ({fm['reproducibility_verdict']}); "
                f"findings: {parsed.severity_counts}; "
                f"pinned payload_manifest_sha256={fm['target']['audited_payload_sha256']}"
            ),
        },
        {
            "@id": parsed.rel_posix,
            "@type": "File",
            "name": f"Adversarial Audit Report: {parsed.audit_id}",
            "description": (
                f"Single-file YAML+Markdown adversarial audit report ({parsed.audit_id}) "
                f"by {aud['model_name']} with verdict {parsed.overall_verdict}."
            ),
            "encodingFormat": "text/markdown",
            "contentSize": str(parsed.size_bytes),
            "sha256": parsed.sha256,
            "creator": {"@id": agent_id},
            "datePublished": str(fm["audit_date"]),
            "about": {"@id": review_id},
            "url": f"{DEFAULT_REPO_URL}/blob/main/{parsed.rel_posix}",
        },
    ]
    return entities, [parsed.rel_posix]
