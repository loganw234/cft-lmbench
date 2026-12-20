# `cft-lmbench` External Adversarial Audit Workflow

This directory defines the machine-enforced adversarial audit protocol embedded inside every
`cft-lmbench` RO-Crate 1.2 package (`audit` and `full` profiles).

## Two-Tier Cryptographic Binding

1. **Tier 1 — Immutable Experiment Payload (`payload_manifest.json`):**
   Hashes every code, benchmark, archived transcript, verification receipt, and documentation
   file inside the crate, excluding only the seal layer (`audits/reports/*.audit.md`,
   `ro-crate-metadata.json`, `ro-crate-preview.html`, `payload_manifest.json`,
   `crate_manifest.json`) and `.git/index` stat caches.
   - `core_experiment_sha256` is **profile-invariant** between the lightweight `audit` crate
     and the `full` crate built from the same commit (excluding `.git/` internals and large
     `artifacts/models/*.tar.gz` bundles while retaining `artifacts/models/SHA256SUMS.txt`).
2. **Tier 2 — Sealed Crate Manifest (`crate_manifest.json`):**
   Hashes every file in the sealed crate including registered audit reports and RO-Crate 1.2
   JSON-LD `Review` / `Rating` entities.

## CLI Commands

```bash
# Build a lightweight audit crate (or --profile full --model-archive <path.tar.gz>)
python3 -B -m cft_lmbench.rocrate build --out-dir /path/to/cft-lmbench-v1.1.0-audit --profile audit --zip

# Verify a single audit report against an existing crate
python3 -B -m cft_lmbench.rocrate verify-audit audits/reports/<audit_id>.audit.md --crate-dir /path/to/crate

# Register validated audit reports into the crate seal layer (without modifying payload_manifest.json)
python3 -B -m cft_lmbench.rocrate register-audits /path/to/crate --zip

# Validate a sealed crate offline (zero network traffic)
python3 -B -m cft_lmbench.rocrate validate /path/to/crate
```
