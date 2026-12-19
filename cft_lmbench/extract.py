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

REASONING_FORMATS_BY_NAME: dict[str, ReasoningFormat] = {
    fmt.name: fmt for fmt in REASONING_FORMATS
}

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n(.*?)```", re.DOTALL)

# Patterns for unrecognized reasoning-like wrappers (never silently ignored).
_UNKNOWN_REASONING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"</?(?:scratchpad|thinking|analysis|reflection|cot|chain_of_thought|"
        r"deliberation|deliberate|internal|inner_monologue|monologue|plan_trace)\b[^>]*>",
        re.IGNORECASE,
    ),
    re.compile(
        r"<\|[^|>\n]*(?:think|thought|reason|analysis|scratch|cot)[^|>\n]*\|>",
        re.IGNORECASE,
    ),
    re.compile(
        r"\[/?(?:THOUGHT|REASONING|SCRATCHPAD|ANALYSIS|THINKING)\]",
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
            if tok not in known_tags and tok not in found:
                found.append(tok)
    return tuple(found)


def _strip_format(
    text: str,
    fmt: ReasoningFormat,
) -> tuple[str, bool, bool, str | None]:
    """Apply one ReasoningFormat.

    Returns (cleaned_text, matched_this_format, is_unclosed, detail).
    """
    op, cl = fmt.open_tag, fmt.close_tag

    # Case 1: Explicit open tag present.
    if op in text:
        cleaned = text
        while op in cleaned:
            start = cleaned.find(op)
            end = cleaned.find(cl, start + len(op))
            if end < 0:
                return (
                    "",
                    True,
                    True,
                    f"unclosed {op!r} block (missing closing {cl!r})",
                )
            cleaned = cleaned[:start] + cleaned[end + len(cl):]
        # Clean stray Harmony end markers if present after final channel marker.
        if fmt.name == "harmony":
            cleaned = cleaned.replace("<|end|>", "").replace("<|return|>", "")
        return cleaned, True, False, None

    # Case 2: Prompt-prefilled implicit open (completion starts inside reasoning and emits close tag).
    if fmt.allow_implicit_open and cl in text:
        idx = text.rfind(cl)
        return text[idx + len(cl):], True, False, None

    return text, False, False, None


def extract_program(
    text: str,
    *,
    expected_lang: str,
    reasoning_format: str | ReasoningFormat | tuple[str, str] | None = "auto",
    reasoning_text: str | None = None,
    finish_reason: str | None = None,
) -> ExtractionResult:
    """Extract a `.cftl` or `.cfta` program with strict reasoning-trace hygiene.

    Parameters
    ----------
    text:
        Assistant `content` string (decoded with `skip_special_tokens=False` on
        local vLLM / HF engines so reasoning tags are preserved).
    expected_lang:
        `"cftl"` or `"cfta"`.
    reasoning_format:
        `"auto"` (try all built-in formats + flag unknown wrappers), `"none"`
        (non-reasoning model), a named format in `REASONING_FORMATS_BY_NAME`,
        a `ReasoningFormat`, or a `(open_tag, close_tag)` tuple.
    reasoning_text:
        Optional structured API reasoning field (`message.reasoning_content` or
        `message.reasoning`) when served separately from `content`.
    finish_reason:
        Optional completion finish reason (`"stop"`, `"length"`, etc.).
    """
    spec = resolve_reasoning_format(reasoning_format)
    has_api_reasoning = bool(reasoning_text and reasoning_text.strip())

    if not text or not text.strip():
        if has_api_reasoning or finish_reason == "length":
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="truncated-thinking" if has_api_reasoning else "truncated-output",
                failure_detail="generation hit length limit or returned empty content after reasoning",
                detected_format="structured-api" if has_api_reasoning else None,
                had_reasoning=has_api_reasoning,
            )
        return ExtractionResult(False, "", "empty-response", "model output was empty")

    cleaned = text
    detected_fmt: str | None = "structured-api" if has_api_reasoning else None
    had_reasoning = has_api_reasoning
    known_tags: set[str] = set()

    if isinstance(spec, ReasoningFormat):
        known_tags.update((spec.open_tag, spec.close_tag))
        cleaned, matched, unclosed, detail = _strip_format(cleaned, spec)
        if unclosed:
            return ExtractionResult(
                ok=False,
                source="",
                failure_code="truncated-thinking",
                failure_detail=detail or "unclosed reasoning block",
                detected_format=spec.name,
                had_reasoning=True,
            )
        if matched:
            detected_fmt = spec.name
            had_reasoning = True
    elif spec == "auto":
        for fmt in REASONING_FORMATS:
            known_tags.update((fmt.open_tag, fmt.close_tag))
        for fmt in REASONING_FORMATS:
            nxt, matched, unclosed, detail = _strip_format(cleaned, fmt)
            if unclosed:
                return ExtractionResult(
                    ok=False,
                    source="",
                    failure_code="truncated-thinking",
                    failure_detail=detail or f"unclosed {fmt.name} reasoning block",
                    detected_format=fmt.name,
                    had_reasoning=True,
                )
            if matched:
                cleaned = nxt
                detected_fmt = fmt.name
                had_reasoning = True
                break

        # Check for unrecognized reasoning wrappers so we NEVER silently scrape inside one.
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
            )

    # Fail closed on length-truncated completions (cft-llm R8 Astra F-02/F-03):
    # even if an earlier closed fence exists in `cleaned`, hitting the generation
    # token cap without EOS must never receive pass or partial credit.
    if finish_reason == "length":
        has_fence = "```" in cleaned
        code = "truncated-thinking" if (had_reasoning and not has_fence) else "truncated-output"
        return ExtractionResult(
            ok=False,
            source="",
            failure_code=code,
            failure_detail="finish_reason='length' (generation hit token cap before EOS)",
            detected_format=detected_fmt,
            had_reasoning=had_reasoning,
        )

    # Refuse any trailing unclosed markdown fence (odd fence count), even if an earlier fence closed.
    if cleaned.count("```") % 2 == 1:
        return ExtractionResult(
            ok=False,
            source="",
            failure_code="truncated-output",
            failure_detail="unclosed markdown code fence",
            detected_format=detected_fmt,
            had_reasoning=had_reasoning,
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
        src = chosen.strip("\r\n") + "\n"
        return ExtractionResult(
            ok=True,
            source=src,
            detected_format=detected_fmt or "plain",
            had_reasoning=had_reasoning,
        )

    stripped = cleaned.strip("\r\n")
    if stripped:
        return ExtractionResult(
            ok=True,
            source=stripped + "\n",
            detected_format=detected_fmt or "plain",
            had_reasoning=had_reasoning,
        )
    return ExtractionResult(
        ok=False,
        source="",
        failure_code="no-code-block",
        failure_detail=f"no {expected_lang} code found after reasoning trace",
        detected_format=detected_fmt,
        had_reasoning=had_reasoning,
    )


def probe_reasoning_format(
    content: str,
    *,
    expected_lang: str = "cftl",
    reasoning_text: str | None = None,
    finish_reason: str | None = None,
) -> FormatProbeResult:
    """Run a 1-sample preflight check to identify a model's reasoning format.

    Returns `status="ok"` when a known format (or plain non-thinking output with
    a fenced code block) is cleanly identified, and `status="needs_user_input"`
    when an unrecognized reasoning tag or ambiguous truncation is seen so the
    runner can stop and ask the user for the model's exact tag pair.
    """
    ext = extract_program(
        content,
        expected_lang=expected_lang,
        reasoning_format="auto",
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
