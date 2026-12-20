# Working on cft-lmbench

Short, and only things that are non-obvious AND have already cost hours.
The README says what this benchmark is; this says what will bite you.

## Start here: one command answers "does it still hold?"

Run inside WSL `cft-gpu`:

```bash
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --budget quick
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --require-all
wsl -d cft-gpu -- bash /mnt/c/Users/logan/source/repos/cft-lmbench/verify/run.sh --list
```

There is **no gate cache across runs**. Each invocation creates a new run id
(`<timestamp>-<commit>`) under `verify/runs/`; `--resume` skips only stages that
already passed in that same run id and refuses to cross commits. Any stage whose
tools are absent is **skipped by name with a reason**; `--require-all` makes any
skip a failure.

## The authority

`cft-fp256`'s `python/cft_golden` (`lang`, `asm`, `seq`, `softfloat`) and
`python/cftc`, pinned at commit `cc7b5c620af6967309e54cc6b78a1221d272ec1c`
(language version `1.4`; `python/` tree `8f9a480d` byte-identical across
`6196267e`, `2cbd7dd1`, `f4c4f7ab`, and `cc7b5c62`) in `cft_lmbench/authority.py`,
**is the authority**.

- Never reimplement a `.cftl` or `.cfta` parser, compiler, or simulator in `cft-lmbench`.
- `load_authority()` enforces full tree integrity (`HEAD:python` tree hash, per-file
  git blob SHA-1, `git ls-files -v` hidden index flags, sibling/orphan `.pyc`
  refusal, ephemeral `sys.pycache_prefix`, and `sys.modules` shadowing checks).
- Every tier (`A`, `B`, `C`, `D`, plus the `A+` `canonical-table` length control and
  seeded `B`/`C` bijection variants in `cft_lmbench/tiers.py`) is a strict, invertible
  token-level bijection `T_k: Canonical <-> Surface_k` whose inverse feeds the pinned
  `cft-fp256` oracle.
- Every refusal must name its code; never degrade silently or accept a drifted
  `cft-fp256` checkout without explicitly updating the pin and recording it.
- Keep `cft-fp256/programs/` strictly **held out** of any benchmark prompt examples.

## Packaging & external audits (RO-Crate 1.2)

`cft_lmbench/rocrate/` packages dual-profile (`audit` + `full`) RO-Crate 1.2 archives sharing
an identical `core_experiment_sha256` (`scripts/build_rocrate.sh`), with offline cold-cache
`roc-validator` verification and a machine-enforced adversarial audit protocol (`audits/`).
**Always build RO-Crates on WSL ext4 (e.g. `/root/cft-llm-work/ro-crate/`), never on `/mnt/c`.**

## The environments (do not confuse them)

| name | what it is | GPUs | role |
|---|---|---|---|
| Windows host | Desktop OS (`c:\Users\logan\source\repos\cft-lmbench`) | RTX 4070 + RTX 5060 Ti | Git working tree & editing only |
| WSL `cft-gpu` | Ubuntu 24.04.5 LTS, Python 3.12.3, CUDA 12.9 & 13.3 | GPU 0: RTX 4070 (12 GiB, `sm_89`); GPU 1: RTX 5060 Ti (16 GiB, `sm_120`) | **All ML venvs, HF cache, eval runs** |
| WSL `cft2204` | Ubuntu 22.04 (Vitis/Vivado FPGA distro) | same | Do **not** use for `cft-lmbench`; has no CUDA toolkit |

**All heavy artifacts live under `/root/cft-llm-work/` or `/root/cft-lmbench-work/` inside WSL `cft-gpu`.**
Never put model weights, venvs, or HF caches on `/mnt/c`.

## Traps that have already bitten

1. **PowerShell here-strings piped into `wsl -- bash` inject `\r\n` (CRLF).**
   Fix: Run committed `.sh` scripts (`.gitattributes` enforces LF) via
   `wsl -d cft-gpu -- bash /mnt/c/.../script.sh`.
2. **PowerShell double-quotes inside single-quoted `wsl -d cft-gpu -- bash -c '...'` get mangled.**
   Fix: Put multi-step commands in a script file; never trust `rc=0` without reading output.
3. **Heterogeneous GPUs (`sm_89` 12 GiB + `sm_120` 16 GiB) and device indices.**
   Fix: Always set `export CUDA_DEVICE_ORDER=PCI_BUS_ID`.
4. **Silent `<think>`-stripping on vLLM / reasoning models.**
   Fix: Always decode with `skip_special_tokens=False`, run the 1-sample preflight
   format probe (`probe_reasoning_format`), and refuse unrecognized wrappers with
   `unknown-reasoning-format`.
5. **Subagent cross-tier contamination.**
   Symptom: Passing Tiers A, B, C, and D of the same `task_id` into one subagent
   context lets the examinee translate its own Tier A answer into Tiers B/C/D.
   Fix: For real subagent evaluations, ALWAYS dispatch **one isolated subagent per
   tier** (never mixing tiers of the same task in one context window).
6. **Keep commits local until reviewed, and include the co-author trailer:**
   `Co-Authored-By: Gemini 4 Neon <noreply@google.com>`.

## The discipline that matters most here

A benchmark claim is only as good as the gate that tried to falsify it. Every
tier bijection and every detector must have a permanent planted-fault negative
control that has been watched to fail (e.g., canonical token leakage refused on
Tiers B/C; untranslated Tier-A solutions failing Tier D and flagging
`prior_leakage=True`), and every milestone belongs in `docs/LEDGER.md`
(append-only, dated, failures kept beside passes).
