# External Adversarial Audit Instructions (`cft-lmbench` RO-Crate 1.2)

You are conducting an **independent, adversarial scientific and engineering audit** of a
sealed `cft-lmbench` RO-Crate 1.2 package. Your goal is to **try to falsify** every claim,
try to break the verifier/benchmark tasks with adversarial or trivial completions, verify
cryptographic and statistical parity against raw archived transcripts, and report every bug,
blind spot, or unsubstantiated claim cleanly without softening negative results.

## 1. Read-Only Crate Discipline

- Treat the unpacked RO-Crate directory as **strictly read-only**.
- Always set `PYTHONDONTWRITEBYTECODE=1` and run Python with `-B` so you never drop
  `__pycache__` inside the crate.
- Write any scratch files, unpacked tarballs, or recomputed JSONs to a temporary directory
  outside the crate (e.g. `W=$(mktemp -d)`).
- Confirm at both the start and end of your audit that `bash validate.sh` exits `0`.

## 2. Required Mechanical Checks

1. **Crate Integrity & RO-Crate 1.2 Offline Compliance:**
   `bash validate.sh`
2. **Unit Tests & Planted-Fault Audit Stress Controls:**
   ```bash
   PYTHONDONTWRITEBYTECODE=1 CFT_FP256_DIR="$PWD/source/cft-fp256" PYTHONPATH="$PWD/source/cft-lmbench" \
     python3 -B -m pytest -p no:cacheprovider source/cft-lmbench/tests
   PYTHONDONTWRITEBYTECODE=1 CFT_FP256_DIR="$PWD/source/cft-fp256" PYTHONPATH="$PWD/source/cft-lmbench" \
     python3 -B -m cft_lmbench.benchmark.audit_stress --check
   ```
3. **Raw Transcript Replay & Mechanistic Verification:**
   Unpack `artifacts/evals/completions-archive.tar.gz` into `$W/evals` and independently spot-check
   or exhaustively rescore completions against `cft_lmbench.verify`, `cft_lmbench.eval.stats`,
   and `cft_lmbench.eval.friction`.
4. **Adversarial Verifier Red-Teaming:**
   Attempt to craft degenerate/cheating `.cftl` or `.cfta` programs that pass `verify_cftl_tier`
   or `verify_cfta_tier` despite violating the mathematical, IEEE-754 rounding, or instruction-contract
   specification of any task.

## 3. Mandatory Claim List (`C-01` through `C-08`)

Every submitted `*.audit.md` report MUST evaluate all eight canonical claims in `claim_verifications`:

- **`C-01`**: Authority pin (`cc7b5c620af6967309e54cc6b78a1221d272ec1c`, `python/` tree `8f9a480d7bef8d34bbdb2ecc61fd5051760965c0`, lang v1.4) and non-reimplementation invariant hold; drift/tamper is refused by named code.
- **`C-02`**: All 250 reference tasks pass across Tiers A, A+, B, C, D with exact Tier B/C/D bijections, zero leaked technical canonical tokens or canonical code-syntax calls in Tier B/C/D user prompts, and non-degeneracy against planted-fault stress checks.
- **`C-03`**: Tier B (opaque-names) & Tier C (opaque-tokens) cleanly separate lexical priors from grammar/structure, with Tier `A+` (canonical-table) implemented, unit-tested, and empirically evaluated on `deepseek-chat` and `deepseek-reasoner` (`lmbench-v1.2` + `lmbench-v1.3` control completions) to decouple lookup-table prompt overhead from lexical stripping.
- **`C-04`**: Tier D (permuted-semantics) reveals systematic pretraining prior interference (`pure_prior_leakage` + single-operator `prior_slip_pair`).
- **`C-05`**: Hardened `lmbench-v1.3` rescoring across archived `v1.0` completions is mechanically reproducible from raw JSONL transcripts and discloses every `pass -> fail` and `fail -> pass` delta.
- **`C-06`**: Authority-backed 11-bucket failure decomposition, reasoning-friction/calibration metrics, and Tier B/C in-trace canonical self-catch rates are mechanically recomputable from raw completions.
- **`C-07`**: Reported statistical intervals and hypothesis tests (Wilson 95% CIs, exact two-sided McNemar, Holm-Bonferroni, paired bootstrap CIs) are numerically sound and consistent with raw transcripts.
- **`C-08`**: Dual-profile (`audit` + `full`) RO-Crate 1.2 packaging passes offline `validate.sh` with zero network traffic, zero secret/cache leaks, and identical `core_experiment_sha256`.

## 4. Submitting Your Report

1. Copy `audits/AUDIT_TEMPLATE.md` to `audits/reports/<audit_id>.audit.md`.
2. Fill in `target.audited_payload_sha256`, `target.audited_core_sha256`, `target.cft_lmbench_commit`,
   and `target.benchmark_manifest_sha256` directly from `payload_manifest.json`.
3. Remove ALL `<REPLACE...>` placeholders and provide concrete crate-relative `evidence_paths`.
4. Verify your report before submission:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-lmbench python3 -B -m cft_lmbench.rocrate \
     verify-audit audits/reports/<audit_id>.audit.md --crate-dir .
   ```
5. Verdict consistency rules:
   - `PASS` / `PASS_WITH_CAVEATS` is **mechanically refused** if any `CRITICAL` or `MAJOR` finding has `status: OPEN`.
   - No `mechanical_checks` entry may be marked `PASS`/`FAIL` when `had_shell_access: false`.
