"""Tests that generated tier prompts stay mechanically synced with TierSpec."""

from __future__ import annotations

from fractions import Fraction

import pytest

from cft_lmbench.authority import LANGUAGES, TIER_IDS, load_authority
from cft_lmbench.prompts import (
    cfta_spec_for_tier,
    cftl_spec_for_tier,
    prompt_bundle_sha256,
    prompt_sha256_by_tier,
    system_prompt_for,
)
from cft_lmbench.tiers import (
    ALL_TIER_IDS,
    canonical_to_surface,
    get_tier_spec,
    build_seeded_tier_spec,
)
from cft_lmbench.verify import verify_cftl_tier


@pytest.mark.parametrize("tier", TIER_IDS)
@pytest.mark.parametrize("lang", LANGUAGES)
def test_prompt_contains_tier_surface_tokens(tier, lang):
    prompt = system_prompt_for(tier, lang)
    spec = get_tier_spec(tier, lang)
    assert f"Tier {tier}" in prompt
    for surf_tok in spec.forward.values():
        assert surf_tok in prompt


def test_tier_d_examples_are_translated():
    cftl_d = cftl_spec_for_tier("D")
    assert "step euler, h = 1/32" in cftl_d
    assert "x > 1/2" in cftl_d

    cfta_d = cfta_spec_for_tier("D")
    assert "sub     acc, acc, tmp" in cfta_d
    assert "ixor      idx, idx, idx" in cfta_d


def test_r1_10_prompt_sha256_by_tier_reflects_bijection_seed():
    """R1-10: prompt_sha256_by_tier(bijection_seed=...) must hash seeded B/C prompts."""
    base = prompt_sha256_by_tier()
    seeded = prompt_sha256_by_tier(bijection_seed=101)
    assert base["A"] == seeded["A"]
    assert base["A+"] == seeded["A+"]
    assert base["D"] == seeded["D"]
    assert base["B"] != seeded["B"]
    assert base["C"] != seeded["C"]


def test_prompt_bundle_hash_is_stable():
    h1 = prompt_bundle_sha256()
    h2 = prompt_bundle_sha256()
    assert h1 == h2
    assert len(h1) == 64


def test_a1_06_and_a1_13_seeded_tier_spec_prompt_and_hash_coverage():
    """Seeded TierSpec flows end-to-end through prompts & scoring; hashes cover all 5 tiers."""
    by_tier = prompt_sha256_by_tier()
    assert set(by_tier.keys()) == set(ALL_TIER_IDS)
    assert len({tuple(sorted(v.items())) for v in by_tier.values()}) == len(ALL_TIER_IDS)

    # Tier A+ includes explicit canonical-table while preserving canonical vocabulary
    p_ap = system_prompt_for("A+", "cftl")
    assert "Tier A+" in p_ap
    assert "canonical-table" in p_ap

    # A1-13: spec bodies document expansion..end, .bank, augadd/augerr, and add (ra+rb)
    p_cftl_a = cftl_spec_for_tier("A")
    p_cfta_a = cfta_spec_for_tier("A")
    assert "expansion" in p_cftl_a
    assert ".bank" in p_cfta_a
    assert "augadd" in p_cfta_a and "augerr" in p_cfta_a
    assert "add" in p_cfta_a and "ra+rb" in p_cfta_a

    # Seeded TierSpec round-trip through prompt + verify_cftl_tier
    auth = load_authority()
    seeded = build_seeded_tier_spec("B", "cftl", seed=99)
    p_seeded = system_prompt_for(seeded, "cftl")
    assert seeded.forward["sin"] in p_seeded
    canon = "system s\nformat fp64\nround rne\nstate x\nnext x = sin(x)\nstep map\n"
    surf = canonical_to_surface(canon, seeded, "cftl")
    v = verify_cftl_tier(
        auth,
        f"```cftl\n{surf}```",
        tier=seeded,
        n_steps=1,
        initial_states=[[Fraction(1, 2)]],
        reference_fn=lambda init, n: [__import__("math").sin(float(init[0]))],
        rel_tol=1e-12,
    )
    assert v.passed, v
