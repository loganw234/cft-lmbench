"""RO-Crate 1.2 packaging, verification, and external adversarial audit kit for cft-lmbench."""

from __future__ import annotations

from .audits import ParsedAuditReport, discover_audit_reports, parse_and_validate_audit
from .builder import build_crate, register_audits, run_roc_validator, validate_crate, zip_crate
from .manifest import (
    build_crate_manifest,
    build_payload_manifest,
    scan_for_leaks,
    verify_manifests,
)
from .schema import (
    AuditError,
    AuditEvidenceRefError,
    AuditFrontmatterError,
    AuditPayloadDriftError,
    AuditPlaceholderError,
    AuditSchemaError,
    AuditSectionError,
    AuthorMetadata,
    CrateArtifactMissingError,
    CrateError,
    CrateIntegrityError,
    CrateSecretLeakError,
    CrateValidationError,
    DEFAULT_CRATE_VERSION,
    MANDATORY_AUDIT_SECTIONS,
    MANDATORY_CLAIM_IDS,
    RO_CRATE_CONTEXT,
    RO_CRATE_SPEC_URI,
    RO_CRATE_VERSION,
)

__all__ = [
    "AuditError",
    "AuditEvidenceRefError",
    "AuditFrontmatterError",
    "AuditPayloadDriftError",
    "AuditPlaceholderError",
    "AuditSchemaError",
    "AuditSectionError",
    "AuthorMetadata",
    "CrateArtifactMissingError",
    "CrateError",
    "CrateIntegrityError",
    "CrateSecretLeakError",
    "CrateValidationError",
    "DEFAULT_CRATE_VERSION",
    "MANDATORY_AUDIT_SECTIONS",
    "MANDATORY_CLAIM_IDS",
    "ParsedAuditReport",
    "RO_CRATE_CONTEXT",
    "RO_CRATE_SPEC_URI",
    "RO_CRATE_VERSION",
    "build_crate",
    "build_crate_manifest",
    "build_payload_manifest",
    "discover_audit_reports",
    "parse_and_validate_audit",
    "register_audits",
    "run_roc_validator",
    "scan_for_leaks",
    "validate_crate",
    "verify_manifests",
    "zip_crate",
]
