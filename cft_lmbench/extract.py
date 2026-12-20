"""Multi-model reasoning-trace format registry, extractor, and preflight probe.

HonestFramework §§3, 4:
- Never assume every reasoning model uses `<think>...</think>`.
- Support known open-weight and API reasoning formats out of the box, including
  prompt-prefilled implicit-open traces (closing tag without opening tag) and
  structured API fields (`reasoning_content` / `finish_reason`).
- Never silently scrape code out of an unrecognized reasoning wrapper: detect
  unknown reasoning-like tags and refuse loudly with `unknown-reasoning-format`
  so the eval runner can stop and request the tag specification from the user.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable


@dataclass(frozen=True)
class ReasoningFormat:
    """Named open/close delimiter specification for inline reasoning traces."""

    name: str
    open_tag: str
    close_tag: str
    allow_implicit_open: bool = True
    prefilled_open: bool = False
    description: str = ""


REASONING_FORMATS: tuple[ReasoningFormat, ...] = (
    ReasoningFormat(
        name="xml-think",
        open_tag="<think>",
        close_tag="</think>",
        allow_implicit_open=True,
        description="Qwen3/Qwen4, DeepSeek-R1, Nemotron, Olmo-Think",
    ),
    ReasoningFormat(
        name="xml-thought",
        open_tag="<thought>",
        close_tag="</thought>",
        allow_implicit_open=True,
        description="Gemma / Gemini-style open-weight thought tags",
    ),
    ReasoningFormat(
        name="xml-reasoning",
        open_tag="<reasoning>",
        close_tag="</reasoning>",
        allow_implicit_open=True,
        description="Phi-4-reasoning / generic XML reasoning tags",
    ),
    ReasoningFormat(
        name="pipe-thought",
        open_tag="<|begin_of_thought|>",
        close_tag="<|end_of_thought|>",
        allow_implicit_open=True,
        description="OpenThinker / Sky-T1 special thought tokens",
    ),
    ReasoningFormat(
        name="pipe-think",
        open_tag="<|think|>",
        close_tag="<|/think|>",
        allow_implicit_open=True,
        description="Pipe-delimited think tokens",
    ),
    ReasoningFormat(
        name="bracket-think",
        open_tag="[THINK]",
        close_tag="[/THINK]",
        allow_implicit_open=True,
        description="Mistral / Magistral bracket reasoning tags",
    ),
    ReasoningFormat(
        name="harmony",
        open_tag="<|channel|>analysis<|message|>",
        close_tag="<|start|>assistant<|channel|>final<|message|>",
        allow_implicit_open=False,
        description="Harmony / GPT-OSS multi-channel reasoning format",
    ),
)

# Explicit-only formats (never auto-detected because an unclosed prefilled prompt
# cannot be distinguished from plain non-thinking text without knowing the template).
EXPLICIT_REASONING_FORMATS: tuple[ReasoningFormat, ...] = (
    ReasoningFormat(
        name="xml-think-prefilled",
        open_tag="<think>",
        close_tag="</think>",
        allow_implicit_open=True,
        prefilled_open=True,
        description="Prompt-prefilled `<think>` (Olmo-3-Think, DeepSeek-R1-Distill)",
    ),
)

REASONING_FORMATS_BY_NAME: dict[str, ReasoningFormat] = {
    fmt.name: fmt for fmt in (*REASONING_FORMATS, *EXPLICIT_REASONING_FORMATS)
}

_EMPTY_THINK_PREFIX_RE = re.compile(r"^\s*<think>\s*</think>\s*", re.IGNORECASE)
_RESPONSE_WRAP_RE = re.compile(r"^\s*<response>\s*(.*?)\s*</response>\s*$", re.DOTALL | re.IGNORECASE)
_RESPONSE_OPEN_RE = re.compile(r"^\s*<response>\s*", re.IGNORECASE)
_RESPONSE_CLOSE_RE = re.compile(r"\s*</response>\s*$", re.IGNORECASE)

_FENCE_RE = re.compile(
    r"(?m)^[ \t]*```[ \t]*([a-zA-Z0-9_+-]*)[^\n]*\r?\n(.*?)^[ \t]*```[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)
_FENCE_LINE_RE = re.compile(r"(?m)^[ \t]*```")

# Patterns for unrecognized reasoning-like wrappers (never silently ignored).
_UNKNOWN_REASONING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"</?(?:scratchpad|thinking|analysis|reflection|cot|chain_of_thought|"
        r"deliberation|deliberate|internal|inner_monologue|monologue|plan_trace|"
        r"think|thought|reasoning)\b[^>]*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\|[^|>\n]*(?:think|thought|reason|analysis|scratch|cot)[^|>\n]*\|>",
        re.IGNORECASE,
    ),
    re.compile(
        r"\[/?(?:THINK|THOUGHT|REASONING|SCRATCHPAD|ANALYSIS|THINKING)\]",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class ExtractionResult:
    ok: bool
    source: str
    failure_code: str | None = None
    failure_detail: str = ""
    detected_format: str | None = None
    had_reasoning: bool = False
    unknown_tags: tuple[str, ...] = ()
    extracted_reasoning: str = ""


@dataclass(frozen=True)
class FormatProbeResult:
    """Outcome of a 1-sample preflight reasoning-format check on a new model."""

    status: str  # "ok" | "needs_user_input"
    format_name: str  # e.g. "xml-think", "structured-api", "plain", "unknown"
    detected_tags: tuple[str, ...] = ()
    message: str = ""


def resolve_reasoning_format(
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = None,
) -> ReasoningFormat | str:
    """Resolve user-supplied format specifier into 'auto', 'none', or a ReasoningFormat."""
    if reasoning_format is None or reasoning_format == "auto":
        return "auto"
    if isinstance(reasoning_format, ReasoningFormat):
        return reasoning_format
    if isinstance(reasoning_format, tuple) and len(reasoning_format) == 2:
        op, cl = reasoning_format
        if not op or not cl:
            raise ValueError("custom reasoning_format tuple must have non-empty (open_tag, close_tag)")
        return ReasoningFormat(name="custom", open_tag=op, close_tag=cl, allow_implicit_open=True)
    if isinstance(reasoning_format, str):
        key = reasoning_format.strip().lower()
        if key in ("none", "plain", "off"):
            return "none"
        if key in REASONING_FORMATS_BY_NAME:
            return REASONING_FORMATS_BY_NAME[key]
        raise ValueError(
            f"unknown reasoning_format {reasoning_format!r}; expected 'auto', 'none', "
            f"(open, close), or one of {tuple(REASONING_FORMATS_BY_NAME)}"
        )
    raise TypeError(f"unsupported reasoning_format type: {type(reasoning_format).__name__}")


def _find_unknown_reasoning_tags(text: str, known_tags: set[str]) -> tuple[str, ...]:
    found: list[str] = []
    for pat in _UNKNOWN_REASONING_PATTERNS:
        for m in pat.finditer(text):
            tok = m.group(0)
            if tok not in found:
                found.append(tok)
    return tuple(found)


def _strip_format(
    text: str,
    fmt: ReasoningFormat,
) -> tuple[str, bool, bool, str | None, str]:
    """Apply one ReasoningFormat with nesting & implicit-open hygiene (A1-07, A3-14).

    Returns (cleaned_text, matched_this_format, is_unclosed, detail, extracted_reasoning).
    """
    op, cl = fmt.open_tag, fmt.close_tag
    # Case-insensitive matching for XML/bracket tags (`<think>`, `[THINK]`), exact for `<|...|>` tokens.
    case_ins = not (op.startswith("<|") or cl.startswith("<|"))
    flags = re.IGNORECASE if case_ins else 0
    tok_re = re.compile(f"({re.escape(op)}|{re.escape(cl)})", flags)
    op_cmp = op.lower() if case_ins else op

    matches = list(tok_re.finditer(text))
    if not matches:
        return text, False, False, None, ""

    # Single-pass state machine supporting:
    # 1. Leading implicit-open close tag (even if followed by explicit open/close blocks)
    # 2. Properly nested explicit `<think>...<think>...</think>...</think>` blocks
    # 3. Unclosed outer or inner blocks -> `is_unclosed=True`
    out_parts: list[str] = []
    trace_parts: list[str] = []
    pos = 0
    depth = 0
    block_start = -1
    matched = False

    for m in matches:
        tok = m.group(0)
        is_open = (tok.lower() == op_cmp) if case_ins else (tok == op)
        if is_open:
            if depth == 0:
                out_parts.append(text[pos : m.start()])
                block_start = m.end()
            depth += 1
            matched = True
        else:
            if depth > 0:
                depth -= 1
                if depth == 0:
                    seg = text[block_start : m.start()]
                    if seg.strip():
                        trace_parts.append(seg)
                    pos = m.end()
                    block_start = -1
            elif fmt.allow_implicit_open:
                # Implicit-open close tag: everything prior to this close tag was reasoning!
                prior = "".join(out_parts) + text[pos : m.start()]
                if prior.strip():
                    trace_parts.append(prior)
                out_parts = []
                pos = m.end()
                matched = True
            else:
                # Stray closing tag for a format that does not allow implicit open.
                continue

    if depth > 0:
        tail = text[block_start:]
        if tail.strip():
            trace_parts.append(tail)
        return (
            "",
            True,
            True,
            f"unclosed {op!r} block (missing closing {cl!r})",
            "\n".join(p for p in trace_parts if p.strip()),
        )

    if not matched:
        return text, False, False, None, ""

    out_parts.append(text[pos:])
    cleaned = "".join(out_parts)
    if fmt.name == "harmony":
        cleaned = cleaned.replace("<|end|>", "").replace("<|return|>", "")
    return cleaned, True, False, None, "\n".join(p for p in trace_parts if p.strip())


def extract_program(
    text: str,
    *,
    expected_lang: str,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    reasoning_text: str | None = None,
    finish_reason: str | None = None,
) -> ExtractionResult:
    """Extract a `.cftl` or `.cfta` program with strict reasoning-trace hygiene."""
    spec = resolve_reasoning_format(reasoning_format)
    api_trace = reasoning_text if isinstance(reasoning_text, str) and reasoning_text.strip() else ""
    has_api_reasoning = bool(api_trace)

    if not text or not text.strip():
        if finish_reason == "length":
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="truncated-thinking" if has_api_reasoning else "truncated-output",
                failure_detail="generation hit length limit before producing final content",
                detected_format="structured-api" if has_api_reasoning else None,
                had_reasoning=has_api_reasoning,
                extracted_reasoning=api_trace,
            )
        if has_api_reasoning:
            if finish_reason == "stop":
                return ExtractionResult(
                    ok=False,
                    source="",
                    failure_code="no-code-block",
                    failure_detail="model finished (stop) with reasoning trace but empty final content",
                    detected_format="structured-api",
                    had_reasoning=True,
                    extracted_reasoning=api_trace,
                )
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="truncated-thinking",
                failure_detail="model returned empty content after reasoning trace",
                detected_format="structured-api",
                had_reasoning=True,
                extracted_reasoning=api_trace,
            )
        return ExtractionResult(False, "", "empty-response", "model output was empty")

    cleaned = text
    detected_fmt: str | None = "structured-api" if has_api_reasoning else None
    had_reasoning = has_api_reasoning
    trace_chunks: list[str] = [api_trace] if api_trace else []
    known_tags: set[str] = set()

    if isinstance(spec, ReasoningFormat):
        known_tags.update((spec.open_tag, spec.close_tag))
        cleaned, matched, unclosed, detail, chunk = _strip_format(cleaned, spec)
        if chunk.strip():
            trace_chunks.append(chunk)
        if unclosed:
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="truncated-thinking",
                failure_detail=detail or "unclosed reasoning block",
                detected_format=spec.name,
                had_reasoning=True,
                extracted_reasoning="\n".join(trace_chunks),
            )
        if not matched and spec.prefilled_open:
            # Prompt prefilled open_tag (e.g. Olmo-3-Think, DeepSeek-R1-Distill),
            # yet completion emitted no closing tag -> unclosed thinking trace (R2-06).
            if cleaned.strip():
                trace_chunks.append(cleaned)
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="truncated-thinking",
                failure_detail=f"prefilled {spec.open_tag!r} block was never closed (missing closing {spec.close_tag!r})",
                detected_format=spec.name,
                had_reasoning=True,
                extracted_reasoning="\n".join(trace_chunks),
            )
        if matched and chunk.strip():
            detected_fmt = spec.name
            had_reasoning = True
    elif spec == "auto":
        for fmt in REASONING_FORMATS:
            known_tags.update((fmt.open_tag, fmt.close_tag))
        # Iterate all built-in formats to fixpoint so mixed formats never slip past an early break.
        changed = True
        while changed:
            changed = False
            for fmt in REASONING_FORMATS:
                nxt, matched, unclosed, detail, chunk = _strip_format(cleaned, fmt)
                if chunk.strip():
                    trace_chunks.append(chunk)
                if unclosed:
                    return ExtractionResult(
                        ok=False,
                        source="",
                        failure_code="truncated-thinking",
                        failure_detail=detail or f"unclosed {fmt.name} reasoning block",
                        detected_format=fmt.name,
                        had_reasoning=True,
                        extracted_reasoning="\n".join(trace_chunks),
                    )
                if matched:
                    cleaned = nxt
                    if chunk.strip():
                        if detected_fmt is None or detected_fmt == "structured-api":
                            detected_fmt = fmt.name
                        had_reasoning = True
                    changed = True

        # Check for any remaining unrecognized or unmatched reasoning wrappers.
        unknown = _find_unknown_reasoning_tags(cleaned, known_tags)
        if unknown:
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="unknown-reasoning-format",
                failure_detail=(
                    f"detected unrecognized reasoning tag(s) {', '.join(unknown)}; "
                    f"supply explicit reasoning_format=(open_tag, close_tag) or add to REASONING_FORMATS"
                ),
                detected_format="unknown",
                had_reasoning=True,
                unknown_tags=unknown,
                extracted_reasoning="\n".join(trace_chunks),
            )
    elif spec == "none":
        # Strip leading empty `<think>\n\n</think>` echo (Qwen3/SmolLM3 non-think mode, R2-10)
        # without marking reasoning present.
        cleaned = _EMPTY_THINK_PREFIX_RE.sub("", cleaned, count=1)

    # Unwrap optional `<response>...</response>` envelope (e.g. IBM Granite-3.3 thinking mode, R2-11).
    if spec != "none":
        m_resp = _RESPONSE_WRAP_RE.match(cleaned)
        if m_resp:
            cleaned = m_resp.group(1)
        elif _RESPONSE_OPEN_RE.match(cleaned):
            cleaned = _RESPONSE_OPEN_RE.sub("", cleaned, count=1)
            cleaned = _RESPONSE_CLOSE_RE.sub("", cleaned, count=1)

    full_trace = "\n".join(trace_chunks)

    # Fail closed on length-truncated completions (cft-llm R8 Astra F-02/F-03):
    # even if an earlier closed fence exists in `cleaned`, hitting the generation
    # token cap without EOS must never receive pass or partial credit.
    if finish_reason == "length":
        return ExtractionResult(
            ok=False,
            source="",
            failure_code="truncated-output",
            failure_detail="finish_reason='length' (generation hit token cap before EOS)",
            detected_format=detected_fmt,
            had_reasoning=had_reasoning,
            extracted_reasoning=full_trace,
        )

    # Refuse any trailing unclosed markdown fence (odd line-anchored fence count).
    if len(_FENCE_LINE_RE.findall(cleaned)) % 2 == 1:
        return ExtractionResult(
            ok=False,
            source="",
            failure_code="truncated-output",
            failure_detail="unclosed markdown code fence",
            detected_format=detected_fmt,
            had_reasoning=had_reasoning,
            extracted_reasoning=full_trace,
        )

    matches = list(_FENCE_RE.finditer(cleaned))
    if matches:
        chosen = None
        for m in matches:
            tag = m.group(1).strip().lower()
            if tag == expected_lang.lower():
                chosen = m.group(2)
        if chosen is None:
            chosen = matches[-1].group(2)
        if not chosen.strip():
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="no-code-block",
                failure_detail=f"empty {expected_lang} markdown code fence",
                detected_format=detected_fmt,
                had_reasoning=had_reasoning,
                extracted_reasoning=full_trace,
            )
        src = chosen.strip("\r\n") + "\n"
        return ExtractionResult(
            ok=True,
            source=src,
            detected_format=detected_fmt or "plain",
            had_reasoning=had_reasoning,
            extracted_reasoning=full_trace,
        )

    stripped = cleaned.strip("\r\n")
    if stripped:
        return ExtractionResult(
            ok=True,
            source=stripped + "\n",
            detected_format=detected_fmt or "plain",
            had_reasoning=had_reasoning,
            extracted_reasoning=full_trace,
        )
    return ExtractionResult(
        ok=False,
        source="",
        failure_code="no-code-block",
        failure_detail=f"no {expected_lang} code found after reasoning trace",
        detected_format=detected_fmt,
        had_reasoning=had_reasoning,
        extracted_reasoning=full_trace,
    )


def probe_reasoning_format(
    content: str,
    *,
    expected_lang: str = "cftl",
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    reasoning_text: str | None = None,
    finish_reason: str | None = None,
    expect_reasoning: bool = False,
) -> FormatProbeResult:
    """Run a 1-sample preflight check to identify a model's reasoning format.

    Returns `status="ok"` when a known format (or plain non-thinking output with
    a fenced code block when `expect_reasoning=False`) is cleanly identified, and
    `status="needs_user_input"` when an unrecognized reasoning tag, missing expected
    reasoning trace (`expect_reasoning=True`), or ambiguous truncation is seen.
    """
    ext = extract_program(
        content,
        expected_lang=expected_lang,
        reasoning_format=reasoning_format,
        reasoning_text=reasoning_text,
        finish_reason=finish_reason,
    )
    if ext.failure_code == "unknown-reasoning-format":
        return FormatProbeResult(
            status="needs_user_input",
            format_name="unknown",
            detected_tags=ext.unknown_tags,
            message=(
                f"Preflight probe detected unrecognized reasoning delimiter(s): "
                f"{', '.join(ext.unknown_tags)}. Please specify --think-tags <open> <close>."
            ),
        )
    if expect_reasoning and not ext.had_reasoning:
        fmt = ext.detected_format or "plain"
        return FormatProbeResult(
            status="needs_user_input",
            format_name=fmt,
            message=(
                f"Preflight probe expected reasoning traces (--expect-reasoning), but received "
                f"format={fmt!r} with no reasoning tags or reasoning_content. Check chat template, "
                f"--system-mode, or chat_template_kwargs."
            ),
        )
    if ext.ok:
        fmt = ext.detected_format or "plain"
        return FormatProbeResult(
            status="ok",
            format_name=fmt,
            message=f"Preflight probe confirmed format: {fmt}",
        )
    if ext.detected_format and ext.detected_format != "unknown":
        return FormatProbeResult(
            status="ok",
            format_name=ext.detected_format,
            message=f"Preflight probe detected known format {ext.detected_format} ({ext.failure_code})",
        )
    return FormatProbeResult(
        status="needs_user_input",
        format_name="ambiguous",
        message=(
            f"Preflight probe could not confirm a reasoning format ({ext.failure_code}: "
            f"{ext.failure_detail}). Inspect raw probe output or specify --think-tags / --think-format none."
        ),
    )


def interactive_resolve_format(
    probe: FormatProbeResult,
    *,
    input_fn=input,
) -> ReasoningFormat | str:
    """Helper for CLI runners: ask the user for tag format when probe needs input."""
    if probe.status == "ok":
        return probe.format_name if probe.format_name in REASONING_FORMATS_BY_NAME else "auto"
    print(f"[cft-lmbench preflight] {probe.message}")
    print(f"  Known formats: {', '.join(REASONING_FORMATS_BY_NAME)}, none")
    raw = input_fn("Enter format name, 'none', or 'OPEN_TAG|CLOSE_TAG': ").strip()
    if "|" in raw and raw not in REASONING_FORMATS_BY_NAME:
        op, cl = (part.strip() for part in raw.split("|", 1))
        return resolve_reasoning_format((op, cl))
    return resolve_reasoning_format(raw)


def list_supported_formats() -> Iterable[ReasoningFormat]:
    return REASONING_FORMATS
