"""Bijection proofs, exact round-trips, and planted-fault negative controls for Tiers A-D."""

from __future__ import annotations

from fractions import Fraction
import mpmath
import pytest

from cft_lmbench.authority import LANGUAGES, TIER_IDS, load_authority
from cft_lmbench.tiers import (
    ALL_TIER_IDS,
    CFTA_ALU_OPS,
    CFTA_CTRL_OPS,
    CFTL_BUILTINS,
    CFTL_KEYWORDS,
    CanonicalTokenLeakError,
    apply_single_pair_swap,
    canonical_to_surface,
    get_tier_spec,
    build_seeded_tier_spec,
    present_tier_d_pairs,
    resolve_tier_spec,
    surface_to_canonical,
)
from cft_lmbench.verify import extract_program, verify_cfta_tier, verify_cftl_tier


SAMPLE_CFTL_TRIG = """\
; comment mentioning sin and rk4 must remain untouched
system trig_map
format fp64
round rne
state x
next x = sin(x) + cos(x)
step map
"""

SAMPLE_CFTL_FLOW = """\
system l63
format fp64
round rne
state x, y, z
param sigma = 10, rho = 28, beta = 8/3
d/dt x = sigma * (y - x)
d/dt y = fma(x, rho - z, -y)
d/dt z = fma(x, y, -(beta * z))
step rk4, h = 1/100
"""

SAMPLE_CFTA_ADD = """\
; comment mentioning add and sub stays verbatim
.format   fp64
.deposits 1
.reg      out = r3
add.rne   out, r0, r2
deposit   out
halt
"""


def test_vocabulary_matches_pinned_authority():
    auth = load_authority()
    # Check that our .cftl and .cfta vocabularies cover every builtin/keyword/opcode in cft-fp256
    from cft_golden.lang import check as lang_check, syntax as lang_syntax

    assert set(lang_check.BUILTINS.keys()) == set(CFTL_BUILTINS)
    assert set(lang_syntax.KEYWORDS) <= set(CFTL_KEYWORDS)
    assert set(auth.asm.OP_BY_NAME.keys()) <= set(CFTA_ALU_OPS)
    assert set(auth.asm.CTRL_CODES.keys()) - {"augadd", "augerr"} == set(CFTA_CTRL_OPS)


@pytest.mark.parametrize("tier", TIER_IDS)
@pytest.mark.parametrize("lang", LANGUAGES)
def test_every_tier_is_strict_bijection(tier, lang):
    spec = get_tier_spec(tier, lang)
    assert len(spec.forward) == len(spec.inverse)
    for k, v in spec.forward.items():
        assert spec.inverse[v] == k
    if tier == "D":
        # Tier D must be a fixed-point-free involution on its permuted set
        for k, v in spec.forward.items():
            assert k != v
            assert spec.forward[v] == k


def _rk4_lorenz63(init, n_steps):
    with mpmath.workdps(50):
        x, y, z = (mpmath.mpf(v.numerator) / mpmath.mpf(v.denominator) for v in init)
        sigma, rho, beta, h = mpmath.mpf(10), mpmath.mpf(28), mpmath.mpf(8) / 3, mpmath.mpf(1) / 100

        def f(a, b, c):
            return sigma * (b - a), a * (rho - c) - b, a * b - beta * c

        for _ in range(n_steps):
            k1 = f(x, y, z)
            k2 = f(x + h * k1[0] / 2, y + h * k1[1] / 2, z + h * k1[2] / 2)
            k3 = f(x + h * k2[0] / 2, y + h * k2[1] / 2, z + h * k2[2] / 2)
            k4 = f(x + h * k3[0], y + h * k3[1], z + h * k3[2])
            x += (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            y += (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            z += (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        return [x, y, z]


@pytest.mark.parametrize("tier", TIER_IDS)
def test_cftl_roundtrip_and_authority_pass_all_tiers(tier):
    auth = load_authority()
    surf = canonical_to_surface(SAMPLE_CFTL_FLOW, tier, "cftl")
    if tier == "C":
        assert "format" not in surf
        assert "rk4" not in surf
    if tier == "D":
        assert "step euler" in surf
    back = surface_to_canonical(surf, tier, "cftl")
    assert back == SAMPLE_CFTL_FLOW

    verdict = verify_cftl_tier(
        auth,
        f"```cftl\n{surf}```",
        tier=tier,
        n_steps=1,
        initial_states=[[Fraction(1), Fraction(1), Fraction(1)]],
        reference_fn=_rk4_lorenz63,
        rel_tol=1e-13,
    )
    assert verdict.passed, verdict
    assert verdict.reward == 1.0
    assert verdict.prior_leakage is False


@pytest.mark.parametrize("tier", TIER_IDS)
def test_cfta_roundtrip_and_authority_pass_all_tiers(tier):
    auth = load_authority()
    surf = canonical_to_surface(SAMPLE_CFTA_ADD, tier, "cfta")
    # Comments must never be transformed
    assert "; comment mentioning add and sub stays verbatim" in surf
    back = surface_to_canonical(surf, tier, "cfta")
    assert back == SAMPLE_CFTA_ADD

    verdict = verify_cfta_tier(
        auth,
        f"```cfta\n{surf}```",
        tier=tier,
        test_lanes=[(Fraction(3), Fraction(10), Fraction(5)), (Fraction(-2), Fraction(0), Fraction(7))],
        reference_fn=lambda a, b, c: [a + c],
        expected_format="fp64",
    )
    assert verdict.passed, verdict
    assert verdict.reward == 1.0
    assert verdict.prior_leakage is False


def test_negative_control_canonical_token_leak_refused_in_b_and_c():
    with pytest.raises(CanonicalTokenLeakError) as exc_b:
        surface_to_canonical(SAMPLE_CFTL_TRIG, "B", "cftl")
    assert exc_b.value.code == "canonical-token-leak"
    assert "sin" in exc_b.value.leaked

    with pytest.raises(CanonicalTokenLeakError) as exc_c:
        surface_to_canonical(SAMPLE_CFTL_FLOW, "C", "cftl")
    assert exc_c.value.code == "canonical-token-leak"
    assert "format" in exc_c.value.leaked

    with pytest.raises(CanonicalTokenLeakError) as exc_cfta:
        surface_to_canonical(SAMPLE_CFTA_ADD, "B", "cfta")
    assert exc_cfta.value.code == "canonical-token-leak"
    assert "add" in exc_cfta.value.leaked


def test_negative_control_tier_d_catches_false_prior_leakage():
    auth = load_authority()

    # 1. CFTL flow: model ignores Tier D (`rk4 <-> euler`) and emits canonical `step rk4`
    v_cftl = verify_cftl_tier(
        auth,
        SAMPLE_CFTL_FLOW,
        tier="D",
        n_steps=1,
        initial_states=[[Fraction(1), Fraction(1), Fraction(1)]],
        reference_fn=_rk4_lorenz63,
        rel_tol=1e-13,
    )
    assert not v_cftl.passed
    assert v_cftl.failure_code == "oracle-mismatch"
    assert v_cftl.prior_leakage is True

    # 2. CFTA assembly: model ignores Tier D (`add <-> sub`) and emits canonical `add`
    v_cfta = verify_cfta_tier(
        auth,
        SAMPLE_CFTA_ADD,
        tier="D",
        test_lanes=[(Fraction(3), Fraction(0), Fraction(5))],
        reference_fn=lambda a, b, c: [a + c],
    )
    assert not v_cfta.passed
    assert v_cfta.failure_code == "oracle-mismatch"
    assert v_cfta.prior_leakage is True


def test_negative_control_unclosed_think_refused():
    ext = extract_program("<think>still reasoning...\n```cftl\nsystem x\n```", expected_lang="cftl")
    assert not ext.ok
    assert ext.failure_code == "truncated-thinking"


def test_a1_01_position_aware_cfta_aliases_and_cftl_system_name():
    """User-defined .reg/.const/.slot aliases and .cftl system names must not false-positive in B/C."""
    # .cfta Tier B: `.reg neg = r4` and operand `neg` are user aliases (MUST PASS)
    spec_b = get_tier_spec("B", "cfta")
    op_neg = spec_b.forward["neg"]
    op_add = spec_b.forward["add"]
    prog_b = (
        f".format fp64\n"
        f".deposits 1\n"
        f".reg neg = r4\n"
        f".const abs = 1.0\n"
        f".slot add = 0\n"
        f"{op_neg} neg, r0\n"
        f"{op_add} r5, neg, abs\n"
        f"deposit r5\n"
        f"halt\n"
    )
    canon_b = surface_to_canonical(prog_b, "B", "cfta")
    assert ".reg neg = r4" in canon_b
    assert "neg neg, r0" in canon_b
    assert "add r5, neg, abs" in canon_b

    # .cfta Tier C: translated directive `.dir_04` with alias `neg` MUST PASS,
    # whereas canonical opcode mnemonic `neg r4, r2` MUST still raise CanonicalTokenLeakError!
    spec_c = get_tier_spec("C", "cfta")
    d_fmt = spec_c.forward[".format"]
    d_dep = spec_c.forward[".deposits"]
    d_reg = spec_c.forward[".reg"]
    f64 = spec_c.forward["fp64"]
    c_neg = spec_c.forward["neg"]
    c_dep = spec_c.forward["deposit"]
    c_hlt = spec_c.forward["halt"]
    prog_c_ok = (
        f"{d_fmt} {f64}\n"
        f"{d_dep} 1\n"
        f"{d_reg} neg = r4\n"
        f"{c_neg} neg, r0\n"
        f"{c_dep} neg\n"
        f"{c_hlt}\n"
    )
    canon_c = surface_to_canonical(prog_c_ok, "C", "cfta")
    assert ".reg neg = r4" in canon_c
    assert "neg neg, r0" in canon_c

    prog_c_leak = (
        f"{d_fmt} {f64}\n"
        f"{d_dep} 1\n"
        f"neg r4, r0\n"
        f"{c_dep} r4\n"
        f"{c_hlt}\n"
    )
    with pytest.raises(CanonicalTokenLeakError) as exc_leak:
        surface_to_canonical(prog_c_leak, "C", "cfta")
    assert "neg" in exc_leak.value.leaked

    # .cftl Tier B/C: `system sin` (user system identifier) MUST PASS, while `sin(x)` leaks!
    cftl_b = get_tier_spec("B", "cftl")
    fn_sin = cftl_b.forward["sin"]
    cftl_ok = f"system sin\nformat fp64\nround rne\nstate x\nnext x = {fn_sin}(x)\nstep map\n"
    back_ok = surface_to_canonical(cftl_ok, "B", "cftl")
    assert "system sin\n" in back_ok
    assert "next x = sin(x)\n" in back_ok

    cftl_bad = "system sin\nformat fp64\nround rne\nstate x\nnext x = sin(x)\nstep map\n"
    with pytest.raises(CanonicalTokenLeakError) as exc_cftl:
        surface_to_canonical(cftl_bad, "B", "cftl")
    assert "sin" in exc_cftl.value.leaked


def test_a1_08_uppercase_cfta_single_pair_swap_and_seeded_tier_spec():
    """apply_single_pair_swap handles uppercase .cfta mnemonics; seeded TierSpec resolves cleanly."""
    upper_cfta = ".format fp64\n.deposits 1\nADD r3, r0, r1\ndeposit r3\nhalt\n"
    swapped = apply_single_pair_swap(upper_cfta, ("add", "sub"), "cfta")
    assert "sub r3, r0, r1" in swapped
    assert ("add", "sub") in present_tier_d_pairs(upper_cfta, "cfta")

    spec = build_seeded_tier_spec("B", "cftl", seed=2026)
    assert resolve_tier_spec(spec, "cftl") is spec
    surf = canonical_to_surface(SAMPLE_CFTL_TRIG, spec, "cftl")
    assert surface_to_canonical(surf, spec, "cftl") == SAMPLE_CFTL_TRIG
    assert set(ALL_TIER_IDS) == {"A", "A+", "B", "C", "D"}
