---
schema_version: "1.0.0"
audit_id: "<REPLACE_AUDIT_ID_e.g._2026-12-20-model-name-01>"
audit_date: "<REPLACE_ISO8601_DATE_e.g._2026-12-20>"
auditor:
  model_name: "<REPLACE_MODEL_NAME>"
  model_id: "<REPLACE_MODEL_ID>"
  provider: "<REPLACE_PROVIDER>"
  reasoning_effort: "<REPLACE_EFFORT_OR_NULL>"
  harness: "<REPLACE_HARNESS>"
  operator: null
  execution_capabilities:
    had_shell_access: true
    had_gpu_access: false
    had_network_access: false
    crate_profile_audited: "audit"
target:
  crate_name: "cft-lmbench"
  crate_version: "<REPLACE_CRATE_VERSION>"
  audited_payload_sha256: "<REPLACE_64_HEX_FROM_payload_manifest.json>"
  audited_core_sha256: "<REPLACE_64_HEX_FROM_payload_manifest.json>"
  cft_lmbench_commit: "<REPLACE_40_HEX_FROM_payload_manifest.json>"
  cft_fp256_commit: "cc7b5c620af6967309e54cc6b78a1221d272ec1c"
  benchmark_manifest_sha256: "<REPLACE_64_HEX_FROM_payload_manifest.json>"
overall_verdict: "PASS_WITH_CAVEATS"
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
    observed_summary: "<REPLACE_OBSERVED_VALIDATE_SUMMARY>"
  - check_id: "PYTEST_SUITE"
    command: "PYTHONDONTWRITEBYTECODE=1 CFT_FP256_DIR=\"$PWD/source/cft-fp256\" PYTHONPATH=\"$PWD/source/cft-lmbench\" python3 -B -m pytest -p no:cacheprovider source/cft-lmbench/tests"
    status: "PASS"
    exit_code: 0
    observed_summary: "<REPLACE_OBSERVED_PYTEST_SUMMARY>"
claim_verifications:
  - claim_id: "C-01"
    claim_summary: "Pinned cft-fp256 authority integrity and refusal guarantees"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["source/cft-lmbench/cft_lmbench/authority.py"]
    notes: "<REPLACE_NOTES_FOR_C01>"
  - claim_id: "C-02"
    claim_summary: "250-task reference validity, tier bijections, prompt hygiene, and audit stress controls"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["source/cft-lmbench/cft_lmbench/benchmark/audit_stress.py"]
    notes: "<REPLACE_NOTES_FOR_C02>"
  - claim_id: "C-03"
    claim_summary: "Tier B/C lexical stripping vs syntax preservation and Tier A+ length control"
    status: "SUPPORTED"
    verification_method: "CODE_AND_ARTIFACT_INSPECTION"
    evidence_paths: ["source/cft-lmbench/cft_lmbench/tiers.py", "source/cft-lmbench/cft_lmbench/prompts.py"]
    notes: "<REPLACE_NOTES_FOR_C03>"
  - claim_id: "C-04"
    claim_summary: "Tier D permuted-semantics pure prior leakage and single-op prior slips"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["source/cft-lmbench/cft_lmbench/verify.py"]
    notes: "<REPLACE_NOTES_FOR_C04>"
  - claim_id: "C-05"
    claim_summary: "Hardened v1.3 rescoring reproducibility across archived completions"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["artifacts/evals/completions-archive.tar.gz", "source/cft-lmbench/docs/mechanistic_diagnostics.json"]
    notes: "<REPLACE_NOTES_FOR_C05>"
  - claim_id: "C-06"
    claim_summary: "Authority-backed 11-bucket failure decomposition, friction calibration, and Tier B/C self-catch"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["source/cft-lmbench/cft_lmbench/eval/stats.py", "source/cft-lmbench/cft_lmbench/eval/friction.py"]
    notes: "<REPLACE_NOTES_FOR_C06>"
  - claim_id: "C-07"
    claim_summary: "Statistical calculations (Wilson 95% CIs, exact McNemar, Holm-Bonferroni, paired bootstrap)"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["source/cft-lmbench/cft_lmbench/eval/stats.py"]
    notes: "<REPLACE_NOTES_FOR_C07>"
  - claim_id: "C-08"
    claim_summary: "RO-Crate 1.2 dual-profile offline validation, zero leaks, and core_experiment_sha256 invariance"
    status: "SUPPORTED"
    verification_method: "MECHANICAL_RECOMPUTATION"
    evidence_paths: ["payload_manifest.json", "validate.sh"]
    notes: "<REPLACE_NOTES_FOR_C08>"
findings: []
disclosures:
  unverified_areas:
    - "Live GPU / API re-generation of model completions was not executed in offline CPU-only audit."
  potential_biases_or_conflicts: "None declared."
  confidence: "HIGH"
---

# External Adversarial Audit Report: `cft-lmbench`

## 1. Executive Summary & Overall Verdict

<REPLACE_EXECUTIVE_SUMMARY_AT_LEAST_20_CHARS>

## 2. Audit Scope, Environment & Methodology

<REPLACE_AUDIT_SCOPE_AND_METHODOLOGY_AT_LEAST_20_CHARS>

## 3. Mechanical Verification & Independent Recomputation

<REPLACE_MECHANICAL_VERIFICATION_DETAILS_AT_LEAST_20_CHARS>

## 4. Claim-by-Claim Falsification Review

<REPLACE_CLAIM_REVIEW_C01_TO_C08_AT_LEAST_20_CHARS>

## 5. Detailed Findings

<REPLACE_DETAILED_FINDINGS_OR_STATE_ZERO_OPEN_FINDINGS_AT_LEAST_20_CHARS>

## 6. Reproducibility & Packaging Assessment

<REPLACE_REPRODUCIBILITY_ASSESSMENT_AT_LEAST_20_CHARS>

## 7. Unverified Areas, Limitations & Conflict Disclosures

<REPLACE_LIMITATIONS_AND_DISCLOSURES_AT_LEAST_20_CHARS>

## 8. Publication Readiness Recommendation

<REPLACE_PUBLICATION_READINESS_RECOMMENDATION_AT_LEAST_20_CHARS>
