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


def test_a1_07_extract_hardened_edge_cases():
    """Permanent regression gate for all Auditor 1 A1-07 extractor edge cases."""
    # 1. Nested same-format tags (depth-aware: outer </think> closes block, decoy ignored)
    nested = (
        "<think>outer <think>inner ```cftl\nsystem decoy\n```</think> still thinking</think>\n"
        "```cftl\nsystem nested_ok\n```\n"
    )
    r1 = extract_program(nested, expected_lang="cftl")
    assert r1.ok, r1
    assert r1.source == "system nested_ok\n"
    assert "still thinking" in r1.extracted_reasoning

    # 2. Case-insensitive <THINK>...</THINK> and unknown [thought]
    upper_think = "<THINK>draft ```cftl\nBAD\n```</THINK>\n```cftl\nsystem upper_ok\n```"
    r2 = extract_program(upper_think, expected_lang="cftl")
    assert r2.ok, r2
    assert r2.source == "system upper_ok\n"

    unk_bracket = "[thought]draft[/thought]\n```cftl\nsystem real\n```"
    r2b = extract_program(unk_bracket, expected_lang="cftl")
    assert not r2b.ok
    assert r2b.failure_code == "unknown-reasoning-format"

    # 3. Multi-format fixpoint: <think> + <thought> both stripped before extraction
    multi = "<think>first</think>\n<thought>second</thought>\n```cftl\nsystem multi_ok\n```"
    r3 = extract_program(multi, expected_lang="cftl")
    assert r3.ok, r3
    assert r3.source == "system multi_ok\n"
    assert "first" in r3.extracted_reasoning and "second" in r3.extracted_reasoning

    # 4. Leading implicit-open close tag followed by explicit reasoning block
    imp_exp = "prefill trace</think>\n<thought>second</thought>\n```cftl\nsystem both_ok\n```"
    r4 = extract_program(imp_exp, expected_lang="cftl")
    assert r4.ok, r4
    assert r4.source == "system both_ok\n"

    # 5. Fence header whitespace / trailing info + inline triple backticks in prose
    prose_fence = (
        "Use ``` to fence code in markdown.\n"
        "``` cftl title=demo\n"
        "system header_ok\n"
        "```\n"
    )
    r5 = extract_program(prose_fence, expected_lang="cftl")
    assert r5.ok, r5
    assert r5.source == "system header_ok\n"

    # 6. Empty code fence must be refused (no-code-block)
    empty_fence = "```cftl\n   \n```\n"
    r6 = extract_program(empty_fence, expected_lang="cftl")
    assert not r6.ok
    assert r6.failure_code == "no-code-block"

    # 7. finish_reason='stop' with empty content + non-empty reasoning -> no-code-block (NOT truncated-thinking!)
    r7 = extract_program("", expected_lang="cftl", reasoning_text="thought done", finish_reason="stop")
    assert not r7.ok
    assert r7.failure_code == "no-code-block"

    # 8. Closed <think>...</think> with empty post-think + finish_reason='length' -> truncated-output
    r8 = extract_program("<think>finished thinking</think>\n", expected_lang="cftl", finish_reason="length")
    assert not r8.ok
    assert r8.failure_code == "truncated-output"


def test_r2_extract_prefilled_empty_think_response_and_expect_reasoning():
    """Permanent regression gate for R2-06, R2-10, R2-11, and R2-14 extractor hardening."""
    # R2-06: xml-think-prefilled classifies unclosed prefilled thinking as truncated-thinking with full trace
    prefilled_trunc = "Let me check step 1: compute sin(x) using fn_01..."
    r_pre = extract_program(
        prefilled_trunc,
        expected_lang="cftl",
        reasoning_format="xml-think-prefilled",
        finish_reason="length",
    )
    assert not r_pre.ok
    assert r_pre.failure_code == "truncated-thinking"
    assert r_pre.detected_format == "xml-think-prefilled"
    assert r_pre.had_reasoning is True
    assert "compute sin(x)" in r_pre.extracted_reasoning

    # Closed prefilled thinking still extracts cleanly
    prefilled_ok = "thinking step 1</think>\n```cftl\nsystem ok\n```\n"
    r_pre_ok = extract_program(
        prefilled_ok,
        expected_lang="cftl",
        reasoning_format="xml-think-prefilled",
        finish_reason="stop",
    )
    assert r_pre_ok.ok
    assert r_pre_ok.detected_format == "xml-think-prefilled"
    assert r_pre_ok.had_reasoning is True
    assert r_pre_ok.source == "system ok\n"

    # R2-10: empty <think>\n\n</think> echo must NOT set had_reasoning or non-empty trace
    empty_think = "<think>\n\n</think>\n\n```cftl\nsystem clean\n```\n"
    r_emp = extract_program(empty_think, expected_lang="cftl", reasoning_format="auto")
    assert r_emp.ok
    assert r_emp.had_reasoning is False
    assert r_emp.detected_format == "plain"
    assert r_emp.extracted_reasoning == ""

    # Under reasoning_format="none", leading empty <think>\n\n</think> before bare code strips cleanly
    empty_bare = "<think>\n\n</think>\n\nsystem clean_bare\n"
    r_emp_none = extract_program(empty_bare, expected_lang="cftl", reasoning_format="none")
    assert r_emp_none.ok
    assert r_emp_none.had_reasoning is False
    assert r_emp_none.source == "system clean_bare\n"

    # R2-11: Granite-3.3 <response>...</response> around bare code unwraps cleanly
    granite_bare = "<think>let me write it</think>\n<response>\nsystem g_ok\nformat fp64\n</response>\n"
    r_gran = extract_program(granite_bare, expected_lang="cftl", reasoning_format="xml-think")
    assert r_gran.ok
    assert r_gran.had_reasoning is True
    assert r_gran.source == "system g_ok\nformat fp64\n"

    # R2-14: probe_reasoning_format(..., expect_reasoning=True) refuses plain output
    p_plain = probe_reasoning_format("```cftl\nsystem s\n```", expected_lang="cftl", expect_reasoning=True)
    assert p_plain.status == "needs_user_input"
    assert p_plain.format_name == "plain"

    # Prefilled truncation on probe passes when xml-think-prefilled + expect_reasoning=True
    p_pre = probe_reasoning_format(
        prefilled_trunc,
        expected_lang="cftl",
        reasoning_format="xml-think-prefilled",
        finish_reason="length",
        expect_reasoning=True,
    )
    assert p_pre.status == "ok"
    assert p_pre.format_name == "xml-think-prefilled"
