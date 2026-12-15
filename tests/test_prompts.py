"""Tests that generated tier prompts stay mechanically synced with TierSpec."""

from __future__ import annotations

import pytest

from cft_lmbench.authority import LANGUAGES, TIER_IDS
from cft_lmbench.prompts import (
    cfta_spec_for_tier,
    cftl_spec_for_tier,
    prompt_bundle_sha256,
    system_prompt_for,
)
from cft_lmbench.tiers import get_tier_spec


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
    assert "add       idx, idx, idx" in cfta_d


def test_prompt_bundle_hash_is_stable():
    h1 = prompt_bundle_sha256()
    h2 = prompt_bundle_sha256()
    assert h1 == h2
    assert len(h1) == 64
