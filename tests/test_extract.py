"""Tests for multi-model reasoning-format extraction, preflight probe, and negative controls."""

from __future__ import annotations

import pytest

from cft_lmbench.extract import (
    REASONING_FORMATS,
    extract_program,
    interactive_resolve_format,
    probe_reasoning_format,
)


@pytest.mark.parametrize("fmt", REASONING_FORMATS)
def test_every_builtin_reasoning_format_extracts_answer_only(fmt):
    # Put decoy bad code inside reasoning block and real code after close tag.
    payload = (
        f"{fmt.open_tag}\n"
        f"draft:\n```cftl\nBROKEN_DRAFT\n```\n"
        f"{fmt.close_tag}\n"
        f"Here is the final answer:\n"
        f"```cftl\nsystem good\n```\n"
    )
    res = extract_program(payload, expected_lang="cftl")
    assert res.ok, res
    assert res.detected_format == fmt.name
    assert res.had_reasoning is True
    assert res.source == "system good\n"


@pytest.mark.parametrize("fmt", REASONING_FORMATS)
def test_unclosed_reasoning_block_refused_as_truncated_thinking(fmt):
    payload = f"{fmt.open_tag}\nthinking...\n```cftl\nsystem leaked_draft\n```\nstill thinking"
    res = extract_program(payload, expected_lang="cftl")
    assert not res.ok
    assert res.failure_code == "truncated-thinking"
    assert res.detected_format == fmt.name


def test_prompt_prefilled_implicit_open_think_tag():
    # Common vLLM/llama.cpp pattern where chat template ends with `<think>\n`
    payload = (
        "Let's work this out step by step.\n"
        "```cfta\nDRAFT\n```\n"
        "</think>\n"
        "```cfta\n.format fp64\n.deposits 1\nhalt\n```\n"
    )
    res = extract_program(payload, expected_lang="cfta")
    assert res.ok, res
    assert res.detected_format == "xml-think"
    assert "DRAFT" not in res.source
    assert ".format fp64" in res.source


def test_structured_api_reasoning_and_length_truncation():
    # Clean API completion with separate reasoning_content
    ok_res = extract_program(
        "```cftl\nsystem ok\n```",
        expected_lang="cftl",
        reasoning_text="long chain of thought",
        finish_reason="stop",
    )
    assert ok_res.ok
    assert ok_res.detected_format == "structured-api"
    assert ok_res.had_reasoning is True

    # Truncated inside reasoning_content (empty content + finish_reason="length")
    trunc_res = extract_program(
        "",
        expected_lang="cftl",
        reasoning_text="still thinking when max_tokens hit...",
        finish_reason="length",
    )
    assert not trunc_res.ok
    assert trunc_res.failure_code == "truncated-thinking"


def test_negative_control_unknown_reasoning_tag_refused_and_triggers_probe():
    # Model uses an unrecognized <scratchpad> wrapper -> MUST NOT scrape inside it!
    raw = "<scratchpad>draft:\n```cftl\nsystem decoy\n```</scratchpad>\n```cftl\nsystem real\n```"
    res = extract_program(raw, expected_lang="cftl")
    assert not res.ok
    assert res.failure_code == "unknown-reasoning-format"
    assert "<scratchpad>" in res.unknown_tags

    probe = probe_reasoning_format(raw, expected_lang="cftl")
    assert probe.status == "needs_user_input"
    assert probe.format_name == "unknown"
    assert "<scratchpad>" in probe.detected_tags

    # Once user supplies the custom tag pair via interactive resolver or tuple, extraction succeeds!
    fmt = interactive_resolve_format(probe, input_fn=lambda _prompt: "<scratchpad> | </scratchpad>")
    res2 = extract_program(raw, expected_lang="cftl", reasoning_format=fmt)
    assert res2.ok
    assert res2.source == "system real\n"


def test_custom_reasoning_format_and_none_mode():
    raw = "<<MY_COT>>draft<<END_COT>>\n```cfta\nhalt\n```"
    res = extract_program(raw, expected_lang="cfta", reasoning_format=("<<MY_COT>>", "<<END_COT>>"))
    assert res.ok
    assert res.source == "halt\n"

    # Explicit 'none' bypasses unknown-tag detection for non-reasoning models
    plain = extract_program("```cftl\nsystem s\n```", expected_lang="cftl", reasoning_format="none")
    assert plain.ok
    assert plain.had_reasoning is False
