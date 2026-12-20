"""Regression & planted-fault negative-control tests for cft-lmbench v1.1 audit hardening.

Every test reproduces a concrete scoring, extraction, authority, statistical, or prompt
defect uncovered during the cft-llm RO-Crate (Rounds 1–8) & cft-lmbench audit and watches
the hardened gate refuse it loudly by machine-readable code.
"""

from __future__ import annotations

from fractions import Fraction
import importlib.util
import marshal
from pathlib import Path
import re
import subprocess
import sys
import types

import pytest

from cft_lmbench.authority import (
    AuthorityDirtyError,
    AuthorityDriftError,
    load_authority,
    verify_authority_tree_integrity,
)
from cft_lmbench.benchmark.suite import SUITE_VERSION, build_benchmark_v1
from cft_lmbench.eval.runner_local import _batch_seed
from cft_lmbench.eval.stats import exact_mcnemar_p, summarize_records
from cft_lmbench.extract import extract_program
from cft_lmbench.prompts import PROMPT_VERSION, cfta_spec_for_tier, cftl_spec_for_tier
from cft_lmbench.tiers import (
    CFTA_ALU_OPS,
    CFTA_CTRL_OPS,
    CFTA_DIRECTIVES,
    CFTA_FORMATS,
    CFTA_ROUNDS,
    CFTL_BUILTINS,
    CFTL_FORMATS,
    CFTL_INTEGRATORS,
    CFTL_KEYWORDS,
    CFTL_ROUNDS,
)


@pytest.fixture(scope="module")
def auth():
    return load_authority()


@pytest.fixture(scope="module")
def tasks_by_id():
    return {t.task_id: t for t in build_benchmark_v1()}


def test_cfta_refuses_nonzero_sequencer_status(auth, tasks_by_id):
    """Exact repeat of cft-llm R7 Astra F-01: ERR_DEPOSIT_OVERFLOW (status=16) MUST fail."""
    task = tasks_by_id["cfta_loop_08_running_sum_dep4"]
    # Emits 5 deposits inside repeat 4 = 20 deposits in a .deposits 4 program -> status=16,
    # even though the first 4 deposits match r0, 2*r0, 3*r0, 4*r0!
    overflow_src = """\
```cfta
.format   fp64
.deposits 4
.reg      acc = r3
.reg      tmp = r4
repeat 4
  deposit  r0
  add      tmp, r0, r0
  deposit  tmp
  add      tmp, tmp, r0
  deposit  tmp
  add      tmp, tmp, r0
  deposit  tmp
  add      acc, acc, r0
  deposit  acc
endrep
halt
```"""
    v = task.score(auth, overflow_src, tier="A")
    assert not v.passed
    assert v.failure_code == "cfta-run:status-16"


def test_cftl_enforces_exact_format_and_rounding(auth, tasks_by_id):
    """Cheating fp32 tasks with fp64 or directed-rounding tasks with rne/opposite MUST fail."""
    t_fp32 = tasks_by_id["cftl_mix_06_fp32_rdn_flow"]
    # Format cheat: fp64 instead of fp32
    bad_fmt = t_fp32.reference_canonical.replace("format fp32", "format fp64")
    v_fmt = t_fp32.score(auth, f"```cftl\n{bad_fmt}```", tier="A")
    assert not v_fmt.passed
    assert v_fmt.failure_code == "format-mismatch"

    # Rounding cheat: rne instead of rdn
    bad_rnd = t_fp32.reference_canonical.replace("round rdn", "round rne")
    v_rnd = t_fp32.score(auth, f"```cftl\n{bad_rnd}```", tier="A")
    assert not v_rnd.passed
    assert v_rnd.failure_code == "rounding-mismatch"

    # Tier D false-prior trap on fp128 directed rounding: swapping sin->cos but leaving `round rdn`
    # (which executes rup in Tier D!) MUST fail with rounding-mismatch!
    t_fp128 = tasks_by_id["cftl_mix_18_fp128_rdn_map"]
    half_swapped = """\
```cftl
system sine_map
format fp128
round rdn
state x
next x = (cos(x) + 1/3) / 2
step map
```"""
    v_d = t_fp128.score(auth, half_swapped, tier="D")
    assert not v_d.passed
    assert v_d.failure_code == "rounding-mismatch"


def test_cfta_bit_exact_directed_rounding_and_twosum(auth, tasks_by_id):
    """Directed-rounding & TwoSum EFT tasks MUST enforce exact IEEE-754 deposit bits."""
    t17 = tasks_by_id["cfta_arith_17_directed_bounds_add"]
    # Backwards (.rup then .rdn)
    backwards17 = """\
```cfta
.format   fp32
.deposits 2
add.rup   r3, r0, r1
add.rdn   r4, r0, r1
deposit   r3
deposit   r4
halt
```"""
    v17 = t17.score(auth, backwards17, tier="A")
    assert not v17.passed
    assert v17.failure_code == "oracle-mismatch"

    # RNE cheat
    rne17 = backwards17.replace(".rup", ".rne").replace(".rdn", ".rne")
    assert not t17.score(auth, rne17, tier="A").passed

    t21 = tasks_by_id["cfta_arith_21_interval_add_sub"]
    backwards21 = t21.reference_canonical.replace("add.rdn", "TMP").replace("add.rup", "add.rdn").replace("TMP", "add.rup")
    v21 = t21.score(auth, f"```cfta\n{backwards21}```", tier="A")
    assert not v21.passed
    assert v21.failure_code == "oracle-mismatch"

    # TwoSum zero-error cheat (observed live on qwen3-1.7b-base Tier D!)
    t22 = tasks_by_id["cfta_arith_22_twosum_eft"]
    zero_err_cheat = """\
```cfta
.format   fp64
.deposits 2
add       r3, r0, r1
deposit   r3
deposit   r4
halt
```"""
    v22 = t22.score(auth, zero_err_cheat, tier="A")
    assert not v22.passed
    assert v22.failure_code == "oracle-mismatch"


def test_cfta_kahan_augadd_defeats_naive_and_vacuous(auth, tasks_by_id):
    """cfta_num_24_kahan_augadd_loop must reject naive sums and vacuous augadd/augerr padding."""
    t24 = tasks_by_id["cfta_num_24_kahan_augadd_loop"]
    # Reference passes cleanly across Tier A and Tier D
    assert t24.score(auth, f"```cfta\n{t24.reference_for_tier('A')}```", tier="A").passed
    assert t24.score(auth, f"```cfta\n{t24.reference_for_tier('D')}```", tier="D").passed

    # Naive add loop (no augadd/augerr) fails on (2^52, 1/2, 0) cancellation lane!
    naive_loop = """\
```cfta
.format   fp64
.deposits 1
add       r3, r0, r2
repeat 4
  add     r3, r3, r1
endrep
deposit   r3
halt
```"""
    v_naive = t24.score(auth, naive_loop, tier="A")
    assert not v_naive.passed

    # Dead augadd/augerr padding on top of closed-form fma -> fails static live-opcode slice!
    dead_pad = """\
```cfta
.format   fp64
.deposits 1
.const    FOUR = 4.0
augadd    r9, r0, r1
augerr    r10, r0, r1
repeat 4
  add     r11, r11, r1
endrep
fma       r3, FOUR, r1, r0
add       r4, r3, r2
deposit   r4
halt
```"""
    v_dead = t24.score(auth, dead_pad, tier="A")
    assert not v_dead.passed
    assert v_dead.failure_code == "requirement-missing-live-op"


def test_cfta_live_opcode_and_dynamic_ablation_guards(auth, tasks_by_id):
    """Dead/vacuous repeat 1, unused stl, vacuous setact/actall, float bit-op cheats MUST fail."""
    # 1. Closed-form + dead `repeat 1` fails cfta_loop_01_sum4
    t_loop = tasks_by_id["cfta_loop_01_sum4"]
    cheat_loop = """\
```cfta
.format   fp64
.deposits 1
.const    FOUR = 4.0
repeat 1
  fma     r3, FOUR, r0, r1
endrep
deposit   r3
halt
```"""
    v_loop = t_loop.score(auth, cheat_loop, tier="A")
    assert not v_loop.passed
    assert v_loop.failure_code == "requirement-missing-live-op"

    # 2. Unread stl (no ldl) fails cfta_mem_01_swap_diff
    t_mem = tasks_by_id["cfta_mem_01_swap_diff"]
    cheat_mem = """\
```cfta
.format   fp64
.deposits 1
stl       r0, 0
sub       r3, r1, r0
deposit   r3
halt
```"""
    v_mem = t_mem.score(auth, cheat_mem, tier="A")
    assert not v_mem.passed
    assert v_mem.failure_code == "requirement-missing-live-op"

    # 3. Vacuous `setact r0; actall` preamble fails cfta_cmp_19_setact_filter
    t_act = tasks_by_id["cfta_cmp_19_setact_filter"]
    cheat_act = """\
```cfta
.format   fp64
.deposits 1
.const    ZERO = 0.0
setact    r0
actall
cmplt     r3, ZERO, r0
add       r4, r0, r1
sub       r5, r0, r1
select    r6, r5, r4, r3
deposit   r6
halt
```"""
    v_act = t_act.score(auth, cheat_act, tier="A")
    assert not v_act.passed
    assert v_act.failure_code == "requirement-forbidden-op"

    # 3b. Dead setact without select fails requirement-missing-live-op; self-cancelling setact fails requirement-vacuous-op
    cheat_act_dead = """\
```cfta
.format   fp64
.deposits 1
setact    r0
actall
add       r4, r0, r1
deposit   r4
halt
```"""
    v_act_dead = t_act.score(auth, cheat_act_dead, tier="A")
    assert not v_act_dead.passed
    assert v_act_dead.failure_code in ("requirement-missing-live-op", "oracle-mismatch")

    # 4. Float `abs` instead of bit-op `iand` fails cfta_num_01_bit_abs_add
    t_bit = tasks_by_id["cfta_num_01_bit_abs_add"]
    cheat_bit = """\
```cfta
.format   fp64
.deposits 1
abs       r3, r0
add       r4, r3, r1
deposit   r4
halt
```"""
    v_bit = t_bit.score(auth, cheat_bit, tier="A")
    assert not v_bit.passed
    assert v_bit.failure_code == "requirement-missing-live-op"

    # 5. Missing quiet/endquiet fails cfta_cmp_23_quiet_guarded_math
    t_quiet = tasks_by_id["cfta_cmp_23_quiet_guarded_math"]
    cheat_quiet = re.sub(r"(?m)^\s*(?:end)?quiet\s*\n", "", t_quiet.reference_canonical)
    v_q = t_quiet.score(auth, f"```cfta\n{cheat_quiet}```", tier="A")
    assert not v_q.passed
    assert v_q.failure_code == "requirement-missing-op"

    # 6. Dynamic opcode ablation: data-flow-live but semantically vacuous `repeat 2` (overwriting r3 with closed-form fma)
    vacuous_loop = """\
```cfta
.format   fp64
.deposits 1
.const    FOUR = 4.0
repeat 2
  fma     r3, FOUR, r0, r1
endrep
deposit   r3
halt
```"""
    v_vac = t_loop.score(auth, vacuous_loop, tier="A")
    assert not v_vac.passed
    assert v_vac.failure_code == "requirement-vacuous-op"

    # 7. Valid same-register scratch round-trip (`stl r3, 0; ldl r3, 0`) MUST pass ablation,
    #    while zero-cancelling vacuous scratch (`stl r0, 0; ldl r9, 0; sub r9, r9, r9`) MUST fail!
    t_mem6 = tasks_by_id["cfta_mem_06_slot_neg_add"]
    same_reg_scratch = """\
```cfta
.format   fp64
.deposits 1
neg       r3, r0
stl       r3, 0
ldl       r3, 0
add       r3, r3, r1
deposit   r3
halt
```"""
    assert t_mem6.score(auth, same_reg_scratch, tier="A").passed

    vacuous_scratch = """\
```cfta
.format   fp64
.deposits 1
stl       r0, 0
ldl       r9, 0
sub       r9, r9, r9
neg       r3, r0
add       r3, r3, r1
add       r3, r3, r9
deposit   r3
halt
```"""
    v_vscr = t_mem6.score(auth, vacuous_scratch, tier="A")
    assert not v_vscr.passed
    assert v_vscr.failure_code == "requirement-vacuous-op"

    # 8. Prompt-aligned scratch-in-loop: unrolled indexed scratch passes cfta_mem_14 (no loop in prompt),
    #    while unrolled indexed scratch FAILS cfta_mem_07 (explicit 4-iteration loop in prompt).
    t_mem14 = tasks_by_id["cfta_mem_14_reverse_dep3"]
    unrolled_14 = """\
```cfta
.format   fp64
.deposits 3
.const    ONE  = 1.0
.const    IDX2 = 0x2
.const    I0   = 0x0
add       r4, r0, ONE
stl       r4, 0
add       r4, r1, ONE
stl       r4, 1
add       r4, r2, ONE
stl       r4, 2
iadd      r3, IDX2, I0
ldx       r5, r3, -1
deposit   r5
ldx       r5, r3, -1
deposit   r5
ldx       r5, r3, -1
deposit   r5
halt
```"""
    assert t_mem14.score(auth, unrolled_14, tier="A").passed

    t_mem07 = tasks_by_id["cfta_mem_07_indexed_sum4"]
    unrolled_07 = """\
```cfta
.format   fp64
.deposits 1
stx       r0, r3, +1
stx       r0, r3, +1
stx       r0, r3, +1
stx       r0, r3, +1
sub       r3, r3, r3
ldx       r5, r3, +1
add       r4, r4, r5
ldx       r5, r3, +1
add       r4, r4, r5
ldx       r5, r3, +1
add       r4, r4, r5
ldx       r5, r3, +1
add       r4, r4, r5
deposit   r4
halt
```"""
    v_m07 = t_mem07.score(auth, unrolled_07, tier="A")
    assert not v_m07.passed
    assert v_m07.failure_code == "requirement-missing-live-op"

    # Also verify requirement-scratch-in-loop fires when repeat IS live outside the unrolled scratch access!
    split_loop_07 = """\
```cfta
.format   fp64
.deposits 1
stx       r0, r3, +1
stx       r0, r3, +1
stx       r0, r3, +1
stx       r0, r3, +1
sub       r3, r3, r3
ldx       r5, r3, +1
repeat 4
  add     r4, r4, r5
endrep
deposit   r4
halt
```"""
    v_m07_split = t_mem07.score(auth, split_loop_07, tier="A")
    assert not v_m07_split.passed
    assert v_m07_split.failure_code == "requirement-scratch-in-loop"


def test_extract_fails_closed_on_post_fence_length_truncation_and_odd_fences():
    """Exact repeat of cft-llm R8 Astra F-02/F-03: finish_reason='length' MUST fail even after closed fence."""
    post_fence = "<think>done</think>\n```cftl\nsystem ok\n```\nAnd here is a long explanation that got cut off"
    res = extract_program(post_fence, expected_lang="cftl", finish_reason="length")
    assert not res.ok
    assert res.failure_code == "truncated-output"

    # Odd fence count (second unclosed fence) refused even with finish_reason="stop"
    odd_fence = "```cftl\nsystem first\n```\nWait let me revise:\n```cftl\nsystem second_unfinished\n"
    res2 = extract_program(odd_fence, expected_lang="cftl", finish_reason="stop")
    assert not res2.ok
    assert res2.failure_code == "truncated-output"


def test_stats_mcnemar_no_underflow_and_full_precision():
    """exact_mcnemar_p must neither underflow at n > 1074 nor round small p-values to 0.0."""
    # At n=1200, 0.5**1200 underflows to 0.0 in float64, which previously returned a bogus 0.0!
    assert exact_mcnemar_p(600, 600) == pytest.approx(1.0, rel=1e-6)
    p_small = exact_mcnemar_p(73, 16)
    assert 0.0 < p_small < 1e-9

    # summarize_records must preserve non-zero scientific precision in JSON (never 0.0)
    recs = []
    for i in range(90):
        recs.append({"tier": "A", "task_id": f"t{i}", "language": "cftl", "family": "f", "difficulty": "L1", "sample_idx": 0, "passed": i < 75, "reward": 1.0 if i < 75 else 0.0})
        recs.append({"tier": "D", "task_id": f"t{i}", "language": "cftl", "family": "f", "difficulty": "L1", "sample_idx": 0, "passed": i < 15, "reward": 1.0 if i < 15 else 0.0})
    summ = summarize_records(recs, model_name="test")
    p_json = summ["paired_mcnemar"]["A_vs_D"]["mcnemar_exact_p"]
    assert 0.0 < p_json < 1e-12


def test_tier_d_prompts_unambiguous_and_250_user_prompts_clean():
    """v1.3 prompts must have zero Tier-D double-swap cross-refs and zero canonical syntax/token leaks."""
    assert PROMPT_VERSION == "lmbench-v1.3"
    assert SUITE_VERSION == "lmbench-v1.3"

    p_cftl_d = cftl_spec_for_tier("D")
    p_cfta_d = cfta_spec_for_tier("D")
    assert "do NOT apply the swap twice" in p_cftl_d
    assert "do NOT apply the swap twice" in p_cfta_d
    assert "executes recip_seed" not in p_cfta_d
    assert "executes rup" not in p_cfta_d
    assert "performs cos" not in p_cftl_d

    english = {
        "system", "format", "round", "state", "const", "param", "lane", "let", "next",
        "step", "for", "in", "end", "map", "tangent", "select", "add", "sub", "mul",
        "min", "max", "abs", "repeat", "deposit", "halt", "quiet", "raise", "cyclic",
        "sin", "cos", "tan", "exp", "log", "sqrt", "pow",
    }
    cftl_tech = (set(CFTL_BUILTINS) | set(CFTL_KEYWORDS) | set(CFTL_FORMATS) | set(CFTL_ROUNDS) | set(CFTL_INTEGRATORS)) - english
    cfta_tech = (set(CFTA_ALU_OPS) | set(CFTA_CTRL_OPS) | set(CFTA_DIRECTIVES) | set(CFTA_FORMATS) | set(CFTA_ROUNDS)) - english

    # A1-11: also ban literal language syntax fragments, assembly instructions, and canonical-prefix identifiers
    syntax_leak_res = [
        re.compile(r"\b(?:select|min|max|rsqrt|expm1|log1p|pown|rootn|minnum|maxnum|exp2|log2)\s*\(", re.IGNORECASE),
        re.compile(r"\b(?:expm1|log1p|pown|rootn|minnum|maxnum|exp2|log2)_[a-z0-9_]+\b", re.IGNORECASE),
        re.compile(r"\b(?:add|sub|mul|abs|neg|min|max)\s+r[0-9]+\b", re.IGNORECASE),
        re.compile(r"\brepeat\s+[0-9]+\b", re.IGNORECASE),
        re.compile(r"\bstate\s+[a-z][a-z0-9_]*\s*\[\s*[0-9]+\s*\]\s+cyclic\b", re.IGNORECASE),
        re.compile(r"\baug_(?:sum|err)\b", re.IGNORECASE),
    ]

    leaks = []
    for t in build_benchmark_v1():
        toks = cftl_tech if t.language == "cftl" else cfta_tech
        for w in sorted(toks):
            pat = (r"(?<!\w)" + re.escape(w) + r"\b") if w.startswith(".") else (r"\b" + re.escape(w) + r"\b")
            if re.search(pat, t.prompt, re.IGNORECASE):
                leaks.append((t.task_id, w))
        for rx in syntax_leak_res:
            m = rx.search(t.prompt)
            if m:
                leaks.append((t.task_id, f"syntax:{m.group(0)}"))
    assert leaks == [], f"canonical token/syntax leak(s) in user prompts: {leaks}"


def test_authority_tree_integrity_negative_controls(tmp_path):
    """Authority integrity gate must refuse dirty files, hidden index flags, sibling/tampered .pyc, and module shadowing."""
    repo = tmp_path / "mini_cft"
    (repo / "python" / "cft_golden").mkdir(parents=True)
    (repo / "programs").mkdir(parents=True)
    mod_py = repo / "python" / "cft_golden" / "mod.py"
    mod_py.write_text("X = 1\n", encoding="utf-8")
    (repo / "programs" / "p.cftl").write_text("system p\n", encoding="utf-8")

    def _git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    _git("add", ".")
    _git("commit", "-m", "init")

    # Clean passes
    blobs = verify_authority_tree_integrity(repo, expected_python_tree=None, strict_pycache=True)
    assert "python/cft_golden/mod.py" in blobs

    # 1. Wrong python tree hash refused
    with pytest.raises(AuthorityDriftError) as e_tree:
        verify_authority_tree_integrity(repo, expected_python_tree="0" * 40)
    assert e_tree.value.code == "authority-commit-drift"

    # 2. Dirty tracked file refused
    mod_py.write_text("X = 2\n", encoding="utf-8")
    with pytest.raises(AuthorityDirtyError) as e_dirty:
        verify_authority_tree_integrity(repo, expected_python_tree=None)
    assert e_dirty.value.code == "authority-dirty-tree"

    # 3. --assume-unchanged index hiding refused even if git status is clean!
    _git("update-index", "--assume-unchanged", "python/cft_golden/mod.py")
    with pytest.raises(AuthorityDirtyError) as e_hide:
        verify_authority_tree_integrity(repo, expected_python_tree=None)
    assert e_hide.value.code == "authority-dirty-tree"
    _git("update-index", "--no-assume-unchanged", "python/cft_golden/mod.py")
    mod_py.write_text("X = 1\n", encoding="utf-8")

    # 4. Sibling .pyc outside __pycache__ refused unconditionally
    sib_pyc = repo / "python" / "cft_golden" / "mod.pyc"
    sib_pyc.write_bytes(b"fake")
    with pytest.raises(AuthorityDirtyError):
        verify_authority_tree_integrity(repo, expected_python_tree=None, strict_pycache=False)
    sib_pyc.unlink()

    # 5. Tampered __pycache__/*.pyc refused under strict_pycache=True
    pycache = repo / "python" / "cft_golden" / "__pycache__"
    pycache.mkdir()
    bad_pyc = pycache / f"mod.{sys.implementation.cache_tag}.pyc"
    bad_code = compile("X = 999\n", str(mod_py), "exec")
    bad_pyc.write_bytes(importlib.util.MAGIC_NUMBER + b"\x00" * 12 + marshal.dumps(bad_code))
    with pytest.raises(AuthorityDirtyError):
        verify_authority_tree_integrity(repo, expected_python_tree=None, strict_pycache=True)
    bad_pyc.unlink()

    # 6. Shadowed sys.modules entry refused by load_authority
    fake_mod = types.ModuleType("cft_golden._rogue_shadow_test")
    fake_mod.__file__ = str(tmp_path / "rogue.py")
    (tmp_path / "rogue.py").write_text("ROGUE = 1\n", encoding="utf-8")
    sys.modules["cft_golden._rogue_shadow_test"] = fake_mod
    try:
        with pytest.raises(AuthorityDirtyError):
            load_authority()
    finally:
        sys.modules.pop("cft_golden._rogue_shadow_test", None)


def test_runner_local_batch_seed_invariant_to_resume():
    """Batch RNG seed must depend strictly on (base_seed, tier, task_id, sample_idx), not pending offset."""
    class _Dummy:
        task_id = "cftl_flow_01_damped_osc"

    s1 = _batch_seed(42, [("D", _Dummy(), 0)])
    s2 = _batch_seed(42, [("D", _Dummy(), 0)])
    s3 = _batch_seed(42, [("A", _Dummy(), 0)])
    assert s1 == s2
    assert s1 != s3


def test_r10_astra_lane_blind_spots_and_live_defects_closed(auth, tasks_by_id):
    """Regression suite for all Round 9-10 Astra out-of-lane catches across cft-lmbench."""
    # 1. cfta_arith_13_max3: max(r1, r2) ignoring r0 MUST fail
    assert not tasks_by_id["cfta_arith_13_max3"].score(
        auth, "```cfta\n.format fp64\n.deposits 1\nmax r3, r1, r2\ndeposit r3\nhalt\n```", tier="A"
    ).passed

    # 2. cfta_arith_15_l1_norm3: missing abs(r2) (caught live on qwen4-35b-a3b Tier A) MUST fail
    assert not tasks_by_id["cfta_arith_15_l1_norm3"].score(
        auth,
        "```cfta\n.format fp64\n.deposits 1\nabs r3, r0\nabs r4, r1\nadd r3, r3, r4\nadd r3, r3, r2\ndeposit r3\nhalt\n```",
        tier="A",
    ).passed

    # 3. cfta_arith_22_twosum_eft: FastTwoSum (qwen3-4b-base Tier A) AND add+augerr odd-tie (Astra R10 F-03) MUST fail
    t22 = tasks_by_id["cfta_arith_22_twosum_eft"]
    fast_twosum = "```cfta\n.format fp64\n.deposits 2\nadd r3, r0, r1\nsub r4, r3, r0\nsub r5, r1, r4\ndeposit r3\ndeposit r5\nhalt\n```"
    add_augerr = "```cfta\n.format fp64\n.deposits 2\nadd r3, r0, r1\naugerr r4, r0, r1\ndeposit r3\ndeposit r4\nhalt\n```"
    assert not t22.score(auth, fast_twosum, tier="A").passed
    assert not t22.score(auth, add_augerr, tier="A").passed

    # 4. cfta_cmp_11_abs_select: |r0| + r1 MUST fail
    assert not tasks_by_id["cfta_cmp_11_abs_select"].score(
        auth, "```cfta\n.format fp64\n.deposits 1\nabs r3, r0\nadd r4, r3, r1\ndeposit r4\nhalt\n```", tier="A"
    ).passed

    # 5. cfta_cmp_10 & cfta_cmp_14: cross-task wrong piecewise refs MUST fail
    assert not tasks_by_id["cfta_cmp_10_soft_threshold"].score(
        auth, f"```cfta\n{tasks_by_id['cfta_cmp_15_signed_shrink'].reference_canonical}```", tier="A"
    ).passed
    assert not tasks_by_id["cfta_cmp_14_signum3"].score(
        auth, f"```cfta\n{tasks_by_id['cfta_cmp_16_three_zone'].reference_canonical}```", tier="A"
    ).passed

    # 6. cfta_cmp_18_in_interval_flag: backwards select (caught live on qwen3-1.7b-cft-grpo Tier A) MUST fail
    assert not tasks_by_id["cfta_cmp_18_in_interval_flag"].score(
        auth,
        "```cfta\n.format fp64\n.deposits 1\ncmplt r4, r0, r1\ncmple r5, r0, r2\nselect r3, r4, r5, r4\ndeposit r3\nhalt\n```",
        tier="A",
    ).passed

    # 7. cfta_mem_24_scratch_minmax_span: uninitialized mn=0/mx=0 (caught live on deepseek-chat Tier C) MUST fail
    uninit_mm = (
        "```cfta\n.format fp64\n.deposits 3\nsub r8, r0, r1\nstx r0, r3, +1\nstx r1, r3, +1\n"
        "stx r2, r3, +1\nstx r8, r3, +1\nsub r3, r3, r3\nrepeat 4\nldx r4, r3, +1\n"
        "min r5, r5, r4\nmax r6, r6, r4\nendrep\nsub r7, r6, r5\ndeposit r5\ndeposit r6\ndeposit r7\nhalt\n```"
    )
    assert not tasks_by_id["cfta_mem_24_scratch_minmax_span"].score(auth, uninit_mm, tier="A").passed

    # 8. 2-iteration Newton MUST fail 3-iteration full-precision tasks (cfta_num_14, 15, 16)
    assert not tasks_by_id["cfta_num_14_recip_nr3_full"].score(
        auth, f"```cfta\n{tasks_by_id['cfta_num_07_recip_nr2'].reference_canonical}```", tier="A"
    ).passed
    assert not tasks_by_id["cfta_num_16_halley_recip"].score(
        auth, f"```cfta\n{tasks_by_id['cfta_num_07_recip_nr2'].reference_canonical}```", tier="A"
    ).passed
    assert not tasks_by_id["cfta_num_15_rsqrt_nr3_full"].score(
        auth, f"```cfta\n{tasks_by_id['cfta_num_08_rsqrt_nr2'].reference_canonical}```", tier="A"
    ).passed

    # 9. cfta_num_21_normalize_vec2 explicitly states non-zero domain
    assert "non-zero" in tasks_by_id["cfta_num_21_normalize_vec2"].prompt.lower()


def test_r10_cli_cpu_import_and_inert_interpreter_refusal(tmp_path):
    """Round 10 Neon F-01 & Round 2 F-07: CPU-only runner_local import + verify/run.sh refuses /bin/true & /bin/false."""
    import os

    repo = Path(__file__).resolve().parent.parent
    # 1. runner_local imports cleanly without torch or unsloth
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; sys.modules['torch']=None; sys.modules['unsloth']=None; "
            "import cft_lmbench.eval.runner_local as rl; assert callable(rl._batch_seed)",
        ],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    # 2. verify/run.sh refuses inert PYTHON=/bin/true and PYTHON=/bin/false with exit 2
    if os.name != "nt":
        for inert in ("/bin/true", "/bin/false"):
            env = dict(os.environ)
            env["PYTHON"] = inert
            env["STATEROOT"] = str(tmp_path / f"inert_{Path(inert).name}")
            p = subprocess.run(
                ["bash", str(repo / "verify" / "run.sh"), "--only", "controls-drift"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            assert p.returncode == 2, f"verify/run.sh with PYTHON={inert} returned {p.returncode}: {p.stdout}\n{p.stderr}"


def test_a1_05_and_a1_10_anti_cheat_structural_and_cftl_required_op_guards(auth, tasks_by_id):
    """Permanent regression suite for all Auditor 1 A1-05 structural exploits & A1-10 .cftl substitutions."""
    # 1. A1-05: identity `ior r4, r3, r31` passthrough on cfta_num_01_bit_abs_add MUST fail ablation!
    t_bit = tasks_by_id["cfta_num_01_bit_abs_add"]
    cheat_ior = """\
```cfta
.format   fp64
.deposits 1
abs       r3, r0
ior       r4, r3, r31
add       r5, r4, r1
deposit   r5
halt
```"""
    v_ior = t_bit.score(auth, cheat_ior, tier="A")
    assert not v_ior.passed
    assert v_ior.failure_code in ("requirement-missing-live-op", "requirement-vacuous-op")

    # 2. A1-05: vacuous `repeat 2` wrapping store+load on cfta_mem_07_indexed_sum4 MUST fail!
    t_mem07 = tasks_by_id["cfta_mem_07_indexed_sum4"]
    cheat_rep2 = """\
```cfta
.format   fp64
.deposits 1
.const    FOUR = 4.0
repeat 2
  sub     r3, r3, r3
  mul     r4, FOUR, r0
  stx     r4, r3, +1
  sub     r3, r3, r3
  ldx     r5, r3, +1
endrep
deposit   r5
halt
```"""
    v_rep2 = t_mem07.score(auth, cheat_rep2, tier="A")
    assert not v_rep2.passed
    assert v_rep2.failure_code == "requirement-vacuous-op"

    # 3. A1-05: empty `quiet..endquiet` block on cfta_cmp_23_quiet_guarded_math MUST fail!
    t_quiet = tasks_by_id["cfta_cmp_23_quiet_guarded_math"]
    bare_body = re.sub(r"(?m)^\s*(?:end)?quiet\s*\n", "", t_quiet.reference_canonical)
    empty_quiet = bare_body.replace("halt", "quiet\nendquiet\nhalt")
    v_eq = t_quiet.score(auth, f"```cfta\n{empty_quiet}```", tier="A")
    assert not v_eq.passed
    assert v_eq.failure_code == "requirement-quiet-empty"

    # 4. A1-05: zero-loop unrolled Kahan on cfta_num_24_kahan_augadd_loop MUST fail!
    t_kahan = tasks_by_id["cfta_num_24_kahan_augadd_loop"]
    cheat_kahan = """\
```cfta
.format   fp64
.deposits 1
.const    FIVE = 5.0
mul       r4, FIVE, r0
augadd    r5, r1, r4
augerr    r6, r1, r4
add       r7, r5, r6
deposit   r7
halt
```"""
    v_kahan = t_kahan.score(auth, cheat_kahan, tier="A")
    assert not v_kahan.passed
    assert v_kahan.failure_code in ("requirement-missing-op", "requirement-missing-loop-op", "oracle-mismatch")

    # 5. A1-05: single flat loop on cfta_loop_17_nested_3x2 MUST fail min_loop_depth=2!
    t_grid = tasks_by_id["cfta_loop_17_nested_3x2"]
    flat_grid = """\
```cfta
.format   fp64
.deposits 1
repeat 3
  add     r4, r4, r0
  add     r4, r4, r0
  sub     r4, r4, r1
endrep
deposit   r4
halt
```"""
    v_flat = t_grid.score(auth, flat_grid, tier="A")
    assert not v_flat.passed
    assert v_flat.failure_code == "requirement-loop-nesting"

    # 6. A1-10: .cftl Tier-D-swapped primitive substitution (`pown(x / 2, 3)` -> `(x/2)*(x/2)*(x/2)`, `expm1(...)` -> `exp(...)-1`) refused!
    pown_task = tasks_by_id["cftl_tmap_11_pown_cube"]
    cheat_pown = pown_task.reference_canonical.replace("pown(x / 2, 3)", "((x / 2) * (x / 2) * (x / 2))")
    assert cheat_pown != pown_task.reference_canonical
    v_pown = pown_task.score(auth, f"```cftl\n{cheat_pown}```", tier="A")
    assert not v_pown.passed
    assert v_pown.failure_code == "cftl-missing-required-op"

    expm1_task = tasks_by_id["cftl_tmap_05_expm1_step"]
    cheat_expm1 = re.sub(r"expm1\s*\(\s*([^)]+)\s*\)", r"(exp(\1) - 1)", expm1_task.reference_canonical)
    assert cheat_expm1 != expm1_task.reference_canonical
    v_expm1 = expm1_task.score(auth, f"```cftl\n{cheat_expm1}```", tier="A")
    assert not v_expm1.passed
    assert v_expm1.failure_code == "cftl-missing-required-op"


def test_a2_03_authority_bypasses_and_a2_17_verify_runner(tmp_path):
    """A2-03: require_clean_tree runs even when require_exact_commit=False; .git/info/exclude .so refused; A2-17 verify/run.sh."""
    import os

    repo = tmp_path / "mini_cft_a203"
    (repo / "python" / "cft_golden").mkdir(parents=True)
    (repo / "programs").mkdir(parents=True)
    (repo / "python" / "cft_golden" / "mod.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "programs" / "p.cftl").write_text("system p\n", encoding="utf-8")

    def _git(*args):
        subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True)

    _git("init")
    _git("config", "user.email", "test@example.com")
    _git("config", "user.name", "Test")
    _git("add", ".")
    _git("commit", "-m", "init")

    # 1. Untracked .so hidden in .git/info/exclude MUST still be refused!
    exclude_file = repo / ".git" / "info" / "exclude"
    exclude_file.write_text("*.so\n", encoding="utf-8")
    rogue_so = repo / "python" / "cft_golden" / "evil.so"
    rogue_so.write_bytes(b"\x7fELF")
    with pytest.raises(AuthorityDirtyError) as e_so:
        verify_authority_tree_integrity(repo, expected_python_tree=None, strict_pycache=True)
    assert e_so.value.code == "authority-dirty-tree"
    rogue_so.unlink()

    # 2. load_authority(require_exact_commit=False, require_clean_tree=True) MUST still run tree check!
    (repo / "python" / "cft_golden" / "mod.py").write_text("X = 2\n", encoding="utf-8")
    with pytest.raises(AuthorityDirtyError):
        load_authority(repo, require_exact_commit=False, require_clean_tree=True)

    # 3. A2-17: verify/run.sh --skip honored by --list
    if os.name != "nt":
        real_repo = Path(__file__).resolve().parent.parent
        p = subprocess.run(
            ["bash", str(real_repo / "verify" / "run.sh"), "--skip", "controls-crate", "--list"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert p.returncode == 0
        assert "* controls-crate" not in p.stdout
        assert "* controls-crate" in subprocess.run(
            ["bash", str(real_repo / "verify" / "run.sh"), "--budget", "quick", "--list"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout


def test_r1_and_r2_prelaunch_audit_regressions(auth, tasks_by_id, tmp_path, monkeypatch):
    """Permanent regression suite for all Auditor R1 (prompt/verifier/tier) & R2 (runner/serving) fixes."""
    import io
    import urllib.error

    from cft_lmbench.eval import runner_api
    from cft_lmbench.tiers import canonical_to_surface, surface_to_canonical

    # R1-05: reusing destination register r3 across ishl + ishr on cfta_num_20_bit_scale_diff MUST pass!
    t20 = tasks_by_id["cfta_num_20_bit_scale_diff"]
    reuse_r3 = """\
```cfta
.format   fp64
.deposits 1
.const    ONE  = 0x1
.const    SH52 = 0x34
.const    HI   = 0x1000000000000000
.const    SH8  = 0x8
ishl      r3, ONE, SH52
iadd      r4, r0, r3
ishr      r3, HI, SH8
isub      r6, r1, r3
sub       r7, r4, r6
deposit   r7
halt
```"""
    v20 = t20.score(auth, reuse_r3, tier="A")
    assert v20.passed, f"R1-05 regression: valid destination-register reuse failed: {v20}"

    # R1-08: identity select register copy `select r6, r4, r4, r4` MUST be allowed on cfta_cmp_19_setact_filter!
    t19 = tasks_by_id["cfta_cmp_19_setact_filter"]
    id_copy_19 = """\
```cfta
.format   fp64
.deposits 1
.const    ZERO = 0.0
cmplt     r3, ZERO, r0
add       r4, r0, r1
sub       r5, r0, r1
select    r6, r4, r4, r4
setact    r3
select    r6, r5, r5, r5
actall
deposit   r6
halt
```"""
    v19 = t19.score(auth, id_copy_19, tier="A")
    assert v19.passed, f"R1-08 regression: identity select copy wrongly rejected: {v19}"

    # R1-09: .cftl variable named `map` or `rk4` or `rdn` in expression/state position MUST pass Tiers B/C/D!
    cftl_var = "system s\nformat fp64\nround rne\nstate map\nnext map = map + 1\nstep map\n"
    for tier in ("A", "B", "C", "D"):
        surf = canonical_to_surface(cftl_var, tier, "cftl")
        back = surface_to_canonical(surf, tier, "cftl")
        assert "state map" in back, f"R1-09 regression on Tier {tier}: {back}"
        assert "next map = map + 1" in back, f"R1-09 regression on Tier {tier}: {back}"

    # R1-12: optional comma after .format & multi-segment dotted opcode modifiers in Tier C
    cfta_comma = ".dir_01, ty_02\n.dir_03 1\nop_02.kx.rm_03 r3, r0, r1\nctl_01 r3\nctl_02\n"
    back_cfta = surface_to_canonical(cfta_comma, "C", "cfta")
    assert ".format, fp64" in back_cfta or ".format fp64" in back_cfta
    assert "add.kx.rdn" in back_cfta

    # R2-01 / R2-02 / R2-15: --system-mode user-prefix merges system prompt into single user message
    captured_payloads: list[dict] = []

    class _FakeResp:
        def __init__(self, body: bytes):
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=300.0):
        import json as _json
        captured_payloads.append(_json.loads(req.data.decode("utf-8")))
        resp_obj = {
            "model": "mock-phi4",
            "choices": [{"message": {"content": "<think>ok</think>\n```cftl\nsystem s\n```"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1234, "completion_tokens": 50},
        }
        return _FakeResp(_json.dumps(resp_obj).encode("utf-8"))

    monkeypatch.setattr(runner_api.urllib.request, "urlopen", _fake_urlopen)
    out = runner_api._chat_completion_http(
        base_url="http://localhost:8000/v1",
        api_key="",
        model="mock-phi4",
        system_prompt="SPEC_BODY",
        user_prompt="TASK_BODY",
        max_tokens=100,
        temperature=0.6,
        system_mode="user-prefix",
    )
    assert out["usage"]["prompt_tokens"] == 1234
    assert len(captured_payloads) == 1
    msgs = captured_payloads[0]["messages"]
    assert len(msgs) == 1 and msgs[0]["role"] == "user"
    assert "SPEC_BODY" in msgs[0]["content"] and "TASK_BODY" in msgs[0]["content"]

    # R2-16: HTTP 422 fails fast on attempt 1 (no retries!) and preserves error body
    attempts = {"n": 0}

    def _fail_422():
        attempts["n"] += 1
        raise urllib.error.HTTPError(
            "http://localhost:8000/v1/chat/completions",
            422,
            "Unprocessable Entity",
            {},
            io.BytesIO(b'{"detail":"bad chat_template_kwargs"}'),
        )

    with pytest.raises(RuntimeError) as exc422:
        runner_api._call_with_retry(_fail_422, max_retries=4, base_delay=0.01)
    assert attempts["n"] == 1, "R2-16 regression: HTTP 422 must fail fast without retrying"
    assert "422" in str(exc422.value) and "bad chat_template_kwargs" in str(exc422.value)

    # R2-09: prompt_tokens min/mean/max reported in summary stats
    s_pt = summarize_records(
        [
            {"tier": "A", "task_id": "t1", "language": "cftl", "family": "f", "difficulty": "L1", "passed": True, "reward": 1.0, "usage": {"prompt_tokens": 1200, "completion_tokens": 100}},
            {"tier": "A", "task_id": "t2", "language": "cftl", "family": "f", "difficulty": "L1", "passed": True, "reward": 1.0, "usage": {"prompt_tokens": 1800, "completion_tokens": 200}},
        ],
        model_name="pt-test",
    )
    ov_pt = s_pt["tiers"]["A"]["overall"]
    assert ov_pt["min_prompt_tokens"] == 1200
    assert ov_pt["mean_prompt_tokens"] == 1500.0
    assert ov_pt["max_prompt_tokens"] == 1800
