#!/usr/bin/env bash
# Front-door verification runner for cft-lmbench (HonestFramework §§3-7, §10).
#
# USAGE
#   bash verify/run.sh                     every stage
#   bash verify/run.sh --budget quick      authority + unit tests + negative controls
#   bash verify/run.sh --budget full       every stage
#   bash verify/run.sh --only authority    by name (refuses unknown names)
#   bash verify/run.sh --skip <name>
#   bash verify/run.sh --require-all       any skipped stage FAILS the run
#   bash verify/run.sh --list              stages, with * on what would run
#   bash verify/run.sh --resume            continue the most recent run (same commit only)
#   bash verify/run.sh --fresh             force a new run id
set -uo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$SCRIPT_DIR/.." && pwd)
WORK_DIR="${CFT_LMBENCH_WORK_DIR:-/root/cft-llm-work}"
STATEROOT="${STATEROOT:-$ROOT/verify/runs}"

if [ -z "${PYTHON:-}" ]; then
  if [ -x "$WORK_DIR/venv/bin/python" ]; then
    PYTHON="$WORK_DIR/venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

export CUDA_DEVICE_ORDER="${CUDA_DEVICE_ORDER:-PCI_BUS_ID}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
if [ "$STATEROOT" != "$ROOT/verify/runs" ]; then
  export PYTEST_ADDOPTS="-p no:cacheprovider${PYTEST_ADDOPTS:+ $PYTEST_ADDOPTS}"
fi

ONLY=""; SKIP=""; REQUIRE_ALL=0; LIST=0; RESUME=""; FRESH=0; BUDGET=""

BUDGET_QUICK=authority,unit,controls-drift,controls-leak-b,controls-prior-d,controls-think-unknown,controls-seq-overflow,controls-cftl-fmt-rnd,controls-post-fence-cap,controls-crate
BUDGET_FULL=""

die () { echo "FATAL: $*" >&2; exit 2; }

while [ $# -gt 0 ]; do
  case "$1" in
    --only)        [ $# -ge 2 ] || die "--only needs a list"; ONLY="$ONLY,$2"; shift 2;;
    --skip)        [ $# -ge 2 ] || die "--skip needs a list"; SKIP="$SKIP,$2"; shift 2;;
    --budget)      [ $# -ge 2 ] || die "--budget needs quick or full"
                   case "$2" in
                     quick) BUDGET=quick; ONLY="$ONLY,$BUDGET_QUICK";;
                     full)  BUDGET=full;;
                     *) die "--budget: unknown budget '$2' (quick, full)";;
                   esac; shift 2;;
    --require-all) REQUIRE_ALL=1; shift;;
    --list)        LIST=1; shift;;
    --resume)      if [ $# -gt 1 ] && [[ ${2:-} != --* ]]; then RESUME=$2; shift 2
                   else RESUME=last; shift; fi;;
    --fresh)       FRESH=1; shift;;
    -h|--help)     sed -n '2,14p' "$0"; exit 0;;
    *)             die "unknown option $1";;
  esac
done

in_list() {
  case ",$2," in *",$1,"*) return 0;; esac
  return 1
}

SELF="${BASH_SOURCE[0]}"
STAGELIST=$(grep -E '^stage [a-z0-9-]+ "' "$SELF" | awk '{print $2}' | tr '\n' ' ')
STAGELIST="${STAGELIST% }"

if [ "$LIST" = 1 ]; then
  while IFS=$'\t' read -r _nm _ds; do
    if { [ -z "$ONLY" ] || in_list "$_nm" "$ONLY"; } && ! in_list "$_nm" "$SKIP"; then _mk="*"; else _mk=" "; fi
    printf '%s %-26s %s\n' "$_mk" "$_nm" "$_ds"
  done < <(grep -E '^stage [a-z0-9-]+ "' "$SELF" \
      | sed -E 's/^stage ([a-z0-9-]+) +"([^"]*)".*/\1\t\2/')
  echo
  if [ -n "$ONLY" ] || [ -n "$SKIP" ]; then
    printf '* = would run%s. Unmarked stages are NOT in this selection.\n' \
        "${BUDGET:+ under --budget $BUDGET}"
  else
    echo "* = would run: every stage (no --only, no --budget)."
  fi
  exit 0
fi

check_names() {
  local n
  for n in $(echo "$2" | tr ',' ' '); do
    [ -z "$n" ] && continue
    case " $STAGELIST " in
      *" $n "*) ;;
      *) echo "ERROR: $1 names unknown stage '$n'" >&2
         echo "       stages: $STAGELIST" >&2
         exit 2;;
    esac
  done
}
check_names --only "$ONLY"
check_names --skip "$SKIP"

COMMIT=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)
FULL_COMMIT=$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo "$COMMIT")
if [ -n "$RESUME" ] && [ "$FRESH" = 1 ]; then
  die "--resume and --fresh are contradictory"
fi
if [ -n "$RESUME" ]; then
  if [ "$RESUME" = last ]; then
    RUNID=$(ls -1 "$STATEROOT" 2>/dev/null | sort | tail -n 1)
    [ -n "$RUNID" ] || die "--resume: no previous run under $STATEROOT"
  else
    RUNID=$RESUME
  fi
  case "$RUNID" in
    *-"$COMMIT") ;;
    *) die "run $RUNID was a different commit than $COMMIT; use --fresh.";;
  esac
else
  RUNID="$(date +%Y%m%d-%H%M%S)-$$-$COMMIT"
fi
RUNDIR="$STATEROOT/$RUNID"
mkdir -p "$RUNDIR"
STAGE_TMP="$(mktemp -d)"
trap 'rm -rf "$STAGE_TMP"' EXIT
JSONL="$RUNDIR/stages.jsonl"

# Positive interpreter liveness probe (blocks inert PYTHON=/bin/true and /bin/false)
PY_PROBE="$("$PYTHON" -B -c "import sys; print(f'CFT_PY_OK {sys.version.split()[0]}')" 2>/dev/null || true)"
case "$PY_PROBE" in
  "CFT_PY_OK "*) PY_VERSION="${PY_PROBE#CFT_PY_OK }" ;;
  *) die "PYTHON=$PYTHON failed positive interpreter liveness probe (got: '$PY_PROBE')" ;;
esac
PY_LABEL="$(basename "$PYTHON")"
RUN_NONCE="$("$PYTHON" -B -c "import secrets; print(secrets.token_hex(8))")"

emit_stage_jsonl() {
  "$PYTHON" -B -c "import json, sys
rec = {'run_id': sys.argv[1], 'commit': sys.argv[2], 'python': sys.argv[3], 'python_version': sys.argv[4], 'stage': sys.argv[5], 'verdict': sys.argv[6]}
if sys.argv[7]: rec['seconds'] = int(sys.argv[7])
if sys.argv[8]: rec['rc'] = int(sys.argv[8])
if sys.argv[9]: rec['reason'] = sys.argv[9]
print(json.dumps(rec, separators=(',', ':')))" \
    "$RUNID" "$FULL_COMMIT" "$PY_LABEL" "$PY_VERSION" "$1" "$2" "${3:-}" "${4:-}" "${5:-}" >> "$JSONL"
}

PASSED=0; FAILED=0; SKIPPED=0; CACHED=0
note () { echo "   $*"; }

echo "== run $RUNID"
echo "   commit $COMMIT ($FULL_COMMIT), python $PYTHON ($PY_VERSION)"
echo "   state in $RUNDIR"
[ -n "$BUDGET" ] && echo "   budget $BUDGET"

STAGE_EXPECT_TOKEN=""

stage() {
  local name=$1 desc=$2; shift 3
  local t0 t1 rc verdict reason="" expect_tok="$STAGE_EXPECT_TOKEN"
  STAGE_EXPECT_TOKEN=""

  if [ -n "$ONLY" ] && ! in_list "$name" "$ONLY"; then
    return 0
  fi
  if [ -f "$RUNDIR/$name.ok" ]; then
    CACHED=$((CACHED+1))
    note "$(printf '%-26s %-7s %s' "$name" "ok" "(passed earlier in this run)")"
    emit_stage_jsonl "$name" "ok-cached" "" "" ""
    return 0
  fi
  if in_list "$name" "$SKIP"; then
    verdict=SKIP; reason="requested"
  elif [ -n "${STAGE_SKIP_REASON:-}" ]; then
    verdict=SKIP; reason=$STAGE_SKIP_REASON
  fi
  if [ "${verdict:-}" = SKIP ]; then
    SKIPPED=$((SKIPPED+1))
    note "$(printf '%-26s %-7s %s' "$name" "SKIP" "$reason")"
    emit_stage_jsonl "$name" "skip" "" "" "$reason"
    [ "$REQUIRE_ALL" = 1 ] && FAILED=$((FAILED+1))
    STAGE_SKIP_REASON=""
    return 0
  fi

  t0=$(date +%s)
  (cd "$STAGE_TMP" && "$@") > "$RUNDIR/$name.log" 2>&1
  rc=$?
  t1=$(date +%s)

  if [ "$rc" -eq 0 ] && [ ! -s "$RUNDIR/$name.log" ]; then
    echo "FAIL: stage $name exited 0 with empty output (possible inert interpreter)" >> "$RUNDIR/$name.log"
    rc=97
  fi
  if [ "$rc" -eq 0 ] && [ -n "$expect_tok" ] && ! grep -qF "$expect_tok" "$RUNDIR/$name.log"; then
    echo "FAIL: stage $name exited 0 without expected positive token '$expect_tok'" >> "$RUNDIR/$name.log"
    rc=98
  fi

  if [ "$rc" -eq 0 ]; then
    rm -f "$RUNDIR/$name.fail"
    : > "$RUNDIR/$name.ok"
    PASSED=$((PASSED+1))
    note "$(printf '%-26s %-7s %ss  %s' "$name" "ok" "$((t1-t0))" "$desc")"
    emit_stage_jsonl "$name" "ok" "$((t1-t0))" "" ""
  else
    : > "$RUNDIR/$name.fail"
    FAILED=$((FAILED+1))
    note "$(printf '%-26s %-7s rc=%s  see %s' "$name" "FAIL" "$rc" "$RUNDIR/$name.log")"
    emit_stage_jsonl "$name" "fail" "" "$rc" ""
  fi
}

# ======================================================================
# THE STAGES (single source of truth; --list and validation grep these)
# ======================================================================

stage authority "pinned cft-fp256 commit, lang version, and tier bijections" -- \
  "$PYTHON" -B -m cft_lmbench.env_check --authority-only

stage unit "pytest suite (authority, 4-tier bijections, prompts, verifier, hardening)" -- \
  "$PYTHON" -B -m pytest -p no:cacheprovider -q "$ROOT/tests"

# Permanent negative controls with positive per-run nonce verification (no exit-code inversion,
# so neither PYTHON=/bin/true nor PYTHON=/bin/false can ever produce a passing receipt).

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-drift $RUN_NONCE"
stage controls-drift "negative control: sabotaged authority commit pin refused by code" -- \
  "$PYTHON" -B -c "import sys; from cft_lmbench.authority import AuthorityDriftError, load_authority
try:
    load_authority(expected_commit='0'*40)
    print('BUG: drifted commit was accepted')
    sys.exit(1)
except AuthorityDriftError as e:
    print('Refused as expected:', e.code, e)
    if e.code == 'authority-commit-drift':
        print('CONTROL_VERIFIED controls-drift $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-leak-b $RUN_NONCE"
stage controls-leak-b "negative control: canonical token in Tier B refused with canonical-token-leak" -- \
  "$PYTHON" -B -c "import sys; from cft_lmbench.tiers import CanonicalTokenLeakError, surface_to_canonical
try:
    surface_to_canonical('system s\nformat fp64\nstate x\nnext x = sin(x)\nstep map\n', 'B', 'cftl')
    print('BUG: canonical sin accepted in Tier B')
    sys.exit(1)
except CanonicalTokenLeakError as e:
    print('Refused as expected:', e.code, e)
    if e.code == 'canonical-token-leak' and 'sin' in e.leaked:
        print('CONTROL_VERIFIED controls-leak-b $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-prior-d $RUN_NONCE"
stage controls-prior-d "negative control: untranslated Tier A on Tier D fails with prior_leakage=True" -- \
  "$PYTHON" -B -c "import sys; from fractions import Fraction; from cft_lmbench.authority import load_authority; from cft_lmbench.verify import verify_cfta_tier
try:
    auth = load_authority()
    src = '.format fp64\n.deposits 1\nadd r3, r0, r2\ndeposit r3\nhalt\n'
    v = verify_cfta_tier(auth, src, tier='D', test_lanes=[(Fraction(3), Fraction(1), Fraction(2))], reference_fn=lambda a, b, c: [a + c])
    print(v)
    if not v.passed and v.failure_code == 'oracle-mismatch' and v.prior_leakage:
        print('CONTROL_VERIFIED controls-prior-d $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-think-unknown $RUN_NONCE"
stage controls-think-unknown "negative control: unrecognized reasoning wrapper refused by code" -- \
  "$PYTHON" -B -c "import sys; from cft_lmbench.extract import extract_program
try:
    bt = chr(96) * 3
    res = extract_program('<scratchpad>draft</scratchpad>\n' + bt + 'cftl\nsystem s\n' + bt, expected_lang='cftl')
    print(res)
    if not res.ok and res.failure_code == 'unknown-reasoning-format':
        print('CONTROL_VERIFIED controls-think-unknown $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-seq-overflow $RUN_NONCE"
stage controls-seq-overflow "negative control: CFTA ERR_DEPOSIT_OVERFLOW (status=16) refused by code" -- \
  "$PYTHON" -B -c "import sys; from cft_lmbench.authority import load_authority; from cft_lmbench.benchmark.suite import build_benchmark_v1
try:
    auth = load_authority()
    t = {x.task_id: x for x in build_benchmark_v1()}['cfta_loop_08_running_sum_dep4']
    bt = chr(96) * 3
    src = bt + 'cfta\n.format fp64\n.deposits 4\nrepeat 4\n  deposit r0\n  add r4, r0, r0\n  deposit r4\n  add r4, r4, r0\n  deposit r4\n  add r4, r4, r0\n  deposit r4\n  deposit r4\nendrep\nhalt\n' + bt
    v = t.score(auth, src, tier='A')
    print(v)
    if not v.passed and v.failure_code == 'cfta-run:status-16':
        print('CONTROL_VERIFIED controls-seq-overflow $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-cftl-fmt-rnd $RUN_NONCE"
stage controls-cftl-fmt-rnd "negative control: CFTL wrong format or wrong rounding refused by code" -- \
  "$PYTHON" -B -c "import sys; from cft_lmbench.authority import load_authority; from cft_lmbench.benchmark.suite import build_benchmark_v1
try:
    auth = load_authority()
    t = {x.task_id: x for x in build_benchmark_v1()}['cftl_mix_06_fp32_rdn_flow']
    bt = chr(96) * 3
    v1 = t.score(auth, bt + 'cftl\n' + t.reference_canonical.replace('format fp32', 'format fp64') + bt, tier='A')
    v2 = t.score(auth, bt + 'cftl\n' + t.reference_canonical.replace('round rdn', 'round rne') + bt, tier='A')
    print(v1, v2)
    if (not v1.passed and v1.failure_code == 'format-mismatch' and not v2.passed and v2.failure_code == 'rounding-mismatch'):
        print('CONTROL_VERIFIED controls-cftl-fmt-rnd $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-post-fence-cap $RUN_NONCE"
stage controls-post-fence-cap "negative control: finish_reason=length after closed fence refused" -- \
  "$PYTHON" -B -c "import sys; from cft_lmbench.extract import extract_program
try:
    bt = chr(96) * 3
    res = extract_program('<think>ok</think>\n' + bt + 'cftl\nsystem s\n' + bt + '\ntrailing...', expected_lang='cftl', finish_reason='length')
    print(res)
    if not res.ok and res.failure_code == 'truncated-output':
        print('CONTROL_VERIFIED controls-post-fence-cap $RUN_NONCE')
        sys.exit(0)
    sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

stage benchmark-v1 "all 250 base tasks x 4 tiers (1,000 instances) pass + 100% B/C leak & D trap verified" -- \
  "$PYTHON" -B -m cft_lmbench.benchmark.freeze --check

stage audit-stress "Astra-style shortcut, single-directive mutation, cross-task & out-of-lane ref stress check" -- \
  "$PYTHON" -B -m cft_lmbench.benchmark.audit_stress --check

STAGE_EXPECT_TOKEN="CONTROL_VERIFIED controls-crate $RUN_NONCE"
stage controls-crate "negative control: tampered RO-Crate payload refused with crate-manifest-mismatch" -- \
  "$PYTHON" -B -c "import sys, tempfile
from pathlib import Path
from cft_lmbench.rocrate.manifest import build_crate_manifest, build_payload_manifest, verify_manifests, write_crate_manifest, write_payload_manifest
from cft_lmbench.rocrate.schema import CrateIntegrityError
try:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / 'README.md').write_text('hello\n', encoding='utf-8')
        pm = build_payload_manifest(root, crate_version='1.1.0', crate_profile='audit', cft_lmbench_commit='a'*40, cft_fp256_commit='b'*40)
        write_payload_manifest(root, pm)
        cm = build_crate_manifest(root, payload_manifest=pm, registered_audits=[])
        write_crate_manifest(root, cm)
        verify_manifests(root)
        (root / 'README.md').write_text('tampered\n', encoding='utf-8')
        try:
            verify_manifests(root)
            print('BUG: tampered crate payload accepted')
            sys.exit(1)
        except CrateIntegrityError as e:
            print('Refused as expected:', e.code, e)
            if e.code == 'crate-manifest-mismatch':
                print('CONTROL_VERIFIED controls-crate $RUN_NONCE')
                sys.exit(0)
            sys.exit(1)
except Exception as e:
    print('UNEXPECTED CRASH IN CONTROL:', type(e).__name__, e)
    sys.exit(1)"

# ======================================================================

echo "== summary"
echo "   passed $PASSED, failed $FAILED, skipped $SKIPPED, cached $CACHED"
echo "   record $JSONL"
if [ "$FAILED" -ne 0 ]; then
  echo "== FAILED"
  exit 1
fi
if [ "$SKIPPED" -ne 0 ] && [ "$REQUIRE_ALL" != 1 ]; then
  echo "== PASSED, with $SKIPPED skipped by name above"
  echo "   (--require-all makes a skip a failure)"
  exit 0
fi
echo "== PASSED"
exit 0
