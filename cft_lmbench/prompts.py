"""Tier-conditioned system prompts generated mechanically from TierSpec.

HonestFramework §4:
- Every tier's specification prompt and few-shot examples are derived directly
  from `tiers.canonical_to_surface(...)` and `TierSpec.forward`, so the prompt
  shown to evaluated models can NEVER drift from the verifier's bijection.
"""

from __future__ import annotations

import hashlib

from .authority import LANGUAGES, TIER_IDS
from .tiers import (
    ALL_TIER_IDS,
    CFTA_ALU_OPS,
    CFTA_CTRL_OPS,
    CFTA_DIRECTIVES,
    CFTA_FORMATS,
    CFTA_PERMUTED_PAIRS,
    CFTA_ROUNDS,
    CFTL_BUILTINS,
    CFTL_FORMATS,
    CFTL_INTEGRATORS,
    CFTL_KEYWORDS,
    CFTL_PERMUTED_PAIRS,
    CFTL_ROUNDS,
    TierSpec,
    canonical_to_surface,
    resolve_tier_spec,
)

PROMPT_VERSION = "lmbench-v1.2"

# Plain-math meanings for every Tier-D permuted canonical token so the Tier-D table
# NEVER cross-references another swapped mnemonic (eliminating double-swap ambiguity).
_CFTL_CANONICAL_GLOSS: dict[str, str] = {
    "sin": "sine: sin(x)",
    "cos": "cosine: cos(x)",
    "asin": "arcsine: arcsin(x)",
    "acos": "arccosine: arccos(x)",
    "exp": "natural exponential: e^x",
    "log": "natural logarithm: ln(x)",
    "expm1": "e^x - 1 (accurate near 0)",
    "log1p": "ln(1 + x) (accurate near 0)",
    "exp2": "base-2 exponential: 2^x",
    "log2": "base-2 logarithm: log2(x)",
    "min": "minimum of two values",
    "max": "maximum of two values",
    "minnum": "IEEE 754 number-preferring minimum",
    "maxnum": "IEEE 754 number-preferring maximum",
    "pown": "integer power: x^n",
    "rootn": "integer n-th root: x^(1/n)",
    "rk4": "4th-order Runge-Kutta integrator",
    "euler": "forward Euler integrator",
    "rdn": "round toward -infinity (down)",
    "rup": "round toward +infinity (up)",
    "<": "strictly less-than comparison",
    ">": "strictly greater-than comparison",
    "<=": "less-than-or-equal comparison",
    ">=": "greater-than-or-equal comparison",
}

_CFTA_CANONICAL_GLOSS: dict[str, str] = {
    "add": "floating-point addition (ra + rc)",
    "sub": "floating-point subtraction (ra - rc)",
    "min": "floating-point minimum",
    "max": "floating-point maximum",
    "minnum": "IEEE 754 number-preferring minimum",
    "maxnum": "IEEE 754 number-preferring maximum",
    "cmplt": "strict less-than comparison (ra < rb -> 1.0 else 0.0)",
    "cmple": "less-than-or-equal comparison (ra <= rb -> 1.0 else 0.0)",
    "iand": "raw bitwise AND",
    "ior": "raw bitwise OR",
    "iadd": "raw 2's-complement integer addition",
    "isub": "raw 2's-complement integer subtraction",
    "ishl": "raw logical left shift",
    "ishr": "raw logical right shift",
    "abs": "floating-point absolute value (|ra|)",
    "neg": "floating-point negation (-ra)",
    "recip_seed": "~8.5-bit reciprocal seed (1 / ra)",
    "rsqrt_seed": "~8.5-bit inverse square-root seed (1 / sqrt(ra))",
    "rdn": "rounding suffix: round toward -infinity (down)",
    "rup": "rounding suffix: round toward +infinity (up)",
}

_CANONICAL_CFTL_EX1 = """\
system decay_osc
format fp64
round rne
state x, v
param k = 1/2
d/dt x = v
d/dt v = -(k * x)
step rk4, h = 1/32"""

_CANONICAL_CFTL_EX2 = """\
system tent_step
format fp64
round rne
state x
let hi = 2 * (1 - x)
let lo = 2 * x
next x = select(x < 1/2, lo, hi)
step map"""

_CANONICAL_CFTA_EX1 = """\
.format   fp64
.deposits 1
.const    TWO = 2.0
.reg      out = r3

fma       out, r0, TWO, r1
deposit   out
halt"""

_CANONICAL_CFTA_EX2 = """\
.format   fp64
.deposits 1
.const    I1  = 0x1
.reg      idx = r3
.reg      acc = r4
.reg      tmp = r5

repeat 4
  stx     r0, idx, +1
endrep
sub       idx, idx, idx
repeat 4
  ldx     tmp, idx, +1
  add     acc, acc, tmp
endrep
deposit   acc
halt"""


def _sym(spec_fwd: dict[str, str], tok: str) -> str:
    return spec_fwd.get(tok, tok)


def _format_mapping_table(pairs: list[tuple[str, str]], col1: str, col2: str) -> str:
    lines = [f"| {col1} | {col2} |", "| :--- | :--- |"]
    for a, b in pairs:
        lines.append(f"| `{a}` | `{b}` |")
    return "\n".join(lines)


def cftl_spec_for_tier(tier: str | TierSpec) -> str:
    """Return the exact .cftl specification brief for Tier A, A+, B, C, D, or a seeded TierSpec."""
    spec = resolve_tier_spec(tier, "cftl")
    m = dict(spec.forward)
    s = lambda tok: _sym(m, tok)  # noqa: E731

    ex1 = canonical_to_surface(_CANONICAL_CFTL_EX1, spec, "cftl")
    ex2 = canonical_to_surface(_CANONICAL_CFTL_EX2, spec, "cftl")

    tier_header = {
        "A": "Tier A (canonical): standard mathematical and structural names.",
        "A+": (
            "Tier A+ (canonical-table control): standard mathematical and structural names, "
            "presented with the exact same explicit lookup-table structure as Tier C to control "
            "for prompt length and table-reading overhead."
        ),
        "B": (
            "Tier B (opaque-names): structural keywords are standard, but ALL built-in "
            "function names are replaced by opaque `op_XX` tokens listed below. "
            "Using standard canonical function names (such as `sin` or `fma`) is ILLEGAL and refused."
        ),
        "C": (
            "Tier C (opaque-tokens): ALL keywords, formats, rounding modes, integrators, and "
            "built-in functions are replaced by opaque tokens listed below. "
            "Using any canonical keyword or built-in name is ILLEGAL and refused."
        ),
        "D": (
            "Tier D (permuted semantics — READ CAREFULLY): surface tokens look familiar, "
            "but the paired functions, integrators, rounding modes, and comparisons below have "
            "SWAPPED meanings. You MUST write the surface token whose Tier D semantics match "
            "the requested mathematical operation (NOT its everyday meaning)."
        ),
    }[spec.tier]

    sections = [
        f"# CFTL (.cftl) Specification — Tier {spec.tier} ({spec.name})",
        "",
        tier_header,
        "",
        "CFTL is a declarative language for bit-exact IEEE 754 dynamical systems (ODEs and maps).",
        "Every written operator executes literally in IEEE 754 arithmetic (no contraction or reassociation).",
        "",
        "## Statements (one per line; `;` starts a comment)",
        f"- `{s('system')} <NAME>` (required, unique)",
        f"- `{s('format')} {s('fp32')} | {s('fp64')} | {s('fp128')} | {s('fp256')}` (required, unique)",
        f"- `{s('round')} {s('rne')} | {s('rtz')} | {s('rdn')} | {s('rup')} | {s('rmm')}` (optional; default `{s('rne')}`)",
        f"- `{s('state')} <svar>, ...` (`NAME`, `NAME[N]`, or `NAME[N] {s('cyclic')}`)",
        f"- `{s('tangent')} <NAME>, ...` (optional variational equations)",
        f"- `{s('const')} <NAME> = <expr>, ...` / `{s('param')} <NAME> = <expr>, ...`",
        f"- `{s('lane')} {s('param')} <NAME> [= <expr>], ...`",
        f"- `{s('let')} <target> = <expr> [{s('for')} i {s('in')} a..b]`",
        f"- `{s('d/dt')} <target> = <expr> [{s('for')} i {s('in')} a..b]` (flows: every state needs exactly one `{s('d/dt')}`)",
        f"- `{s('next')} <target> = <expr> [{s('for')} i {s('in')} a..b]` (maps: every state needs exactly one `{s('next')}`)",
        f"- `{s('step')} {s('rk4')}, h = <expr>` (4th-order Runge-Kutta) | `{s('step')} {s('euler')}, h = <expr>` (forward Euler)",
        f"- `{s('step')} {s('stormer-verlet')}, h = <expr>, q = (<names>), p = (<names>)`",
        f"- `{s('step')} {s('map')}` (for `{s('next')}` maps)",
        f"- `{s('expansion')} <NAME> ... {s('end')}` (optional reusable expansion block)",
        "",
        "## Operators & Built-ins",
        f"- Arithmetic: `+`, `-`, `*`, `/`, unary `-`, `{s('fma')}(a, b, c)` (= a*b+c in one rounding), `{s('sqrt')}(a)`",
        f"- Comparisons & select: `{s('<')}` (less-than), `{s('<=')}` (less-or-equal), `{s('>')}` (greater-than), `{s('>=')}` (greater-or-equal), `==`, `{s('select')}(cond, a, b)`",
        f"- Sign & extrema: `{s('abs')}(a)`, `{s('copysign')}(a, b)`, `{s('min')}(a, b)`, `{s('max')}(a, b)`, `{s('minnum')}(a, b)`, `{s('maxnum')}(a, b)`",
        f"- Transcendentals: `{s('exp')}`, `{s('expm1')}`, `{s('exp2')}`, `{s('log')}`, `{s('log1p')}`, `{s('log2')}`, "
        f"`{s('sin')}`, `{s('cos')}`, `{s('tan')}`, `{s('atan')}`, `{s('asin')}`, `{s('acos')}`, `{s('atan2')}(y, x)`, "
        f"`{s('pow')}(x, y)`, `{s('powr')}(x, y)`, `{s('pown')}(x, n)`, `{s('rootn')}(x, n)`, `{s('compound')}(x, n)`",
    ]

    if spec.tier in ("A+", "B", "C"):
        sections += [
            "",
            "## Built-in Function Dictionary (Surface Token -> Meaning)",
            _format_mapping_table([(s(tok), tok) for tok in CFTL_BUILTINS], "Surface token", "Mathematical meaning"),
        ]
    if spec.tier in ("A+", "C"):
        sections += [
            "",
            "## Structural Token Dictionary (Surface Token -> Role)",
            _format_mapping_table(
                [(s(tok), tok) for tok in (*CFTL_KEYWORDS, *CFTL_FORMATS, *CFTL_ROUNDS, *CFTL_INTEGRATORS)],
                "Surface token",
                "Grammar role",
            ),
        ]
    if spec.tier == "D":
        rows = []
        for a, b in CFTL_PERMUTED_PAIRS:
            rows.append((a, _CFTL_CANONICAL_GLOSS[b]))
            rows.append((b, _CFTL_CANONICAL_GLOSS[a]))
        sections += [
            "",
            "## Tier D Semantic Permutation Table (Surface Token -> Executed Math)",
            "Note: The spec sections above already reflect these Tier D meanings; this table summarizes the exact same mapping (do NOT apply the swap twice).",
            _format_mapping_table(rows, "Write this Tier-D surface token", "Mathematical operation actually executed"),
        ]

    sections += [
        "",
        "## Strict Rules",
        f"- NEVER mix `{s('d/dt')}` and `{s('next')}` in one system.",
        "- Every declared constant, parameter, and local binding MUST be used.",
        "- No `^` or `**` power operator; no `!=`; no chained comparisons.",
        "",
        "## Examples",
        "Example 1 (4th-order Runge-Kutta damped/harmonic flow):",
        f"```cftl\n{ex1}\n```",
        "",
        "Example 2 (piecewise map using less-than comparison):",
        f"```cftl\n{ex2}\n```",
    ]
    return "\n".join(sections) + "\n"


def cfta_spec_for_tier(tier: str | TierSpec) -> str:
    """Return the exact .cfta specification brief for Tier A, A+, B, C, D, or a seeded TierSpec."""
    spec = resolve_tier_spec(tier, "cfta")
    m = dict(spec.forward)
    s = lambda tok: _sym(m, tok)  # noqa: E731

    ex1 = canonical_to_surface(_CANONICAL_CFTA_EX1, spec, "cfta")
    ex2 = canonical_to_surface(_CANONICAL_CFTA_EX2, spec, "cfta")

    tier_header = {
        "A": "Tier A (canonical): standard sequencer directives, control ops, and ALU mnemonics.",
        "A+": (
            "Tier A+ (canonical-table control): standard sequencer directives, control ops, and "
            "ALU mnemonics, presented with the exact same explicit lookup-table structure as Tier C "
            "to control for prompt length and table-reading overhead."
        ),
        "B": (
            "Tier B (opaque-names): directives and control instructions are standard, but ALL "
            "ALU mnemonics are replaced by opaque `op_XX` tokens listed below. "
            "Using canonical ALU names (such as `add` or `fma`) is ILLEGAL and refused."
        ),
        "C": (
            "Tier C (opaque-tokens): directives, formats, rounding suffixes, control instructions, "
            "and ALU mnemonics are ALL replaced by opaque tokens listed below. "
            "Using any canonical directive/opcode/format/rounding name is ILLEGAL and refused."
        ),
        "D": (
            "Tier D (permuted semantics — READ CAREFULLY): surface mnemonics look familiar, "
            "but the paired ALU instructions and rounding suffixes below have SWAPPED meanings. "
            "You MUST emit the surface mnemonic whose Tier D behavior implements the required math."
        ),
    }[spec.tier]

    sections = [
        f"# CFTA (.cfta) Sequencer Assembly Specification — Tier {spec.tier} ({spec.name})",
        "",
        tier_header,
        "",
        "Each lane has 32 format-width registers `r0..r31`: inputs arrive in `r0` (a), `r1` (b), `r2` (c); `r3..r31` start at `+0.0`.",
        "",
        "## Directives (top of file; `;` starts a comment; case-insensitive)",
        f"- `{s('.format')} {s('fp32')} | {s('fp64')} | {s('fp128')} | {s('fp256')}` (REQUIRED, FIRST directive)",
        f"- `{s('.deposits')} N` (REQUIRED; max `{s('deposit')}` calls per lane)",
        f"- `{s('.const')} NAME = value` (decimal, hex-float, or raw hex bits)",
        f"- `{s('.reg')} NAME = rN` / `{s('.slot')} NAME = N` / `{s('.scratch')} N` / `{s('.bank')} NAME` (optional)",
        "",
        "## ALU Instructions: `op[.rnd] rd, <operands>`",
        f"Optional rounding suffix: `.{s('rne')}` (default), `.{s('rtz')}`, `.{s('rdn')}` (down/-inf), `.{s('rup')}` (up/+inf), `.{s('rmm')}`.",
        f"- 3-operand: `{s('fma')} rd, ra, rb, rc` (ra*rb+rc); `{s('select')} rd, ra, rb, rc` (ra if |rc|!=0 else rb)",
        f"- 2-operand float: `{s('add')}` (ra+rb), `{s('sub')}` (ra-rb), `{s('mul')}` (ra*rb), `{s('copysign')}`, `{s('min')}`, `{s('max')}`, `{s('minnum')}`, `{s('maxnum')}`, `{s('cmplt')}`, `{s('cmple')}`, `{s('cmpeq')}`",
        f"- 1-operand float: `{s('abs')}`, `{s('neg')}`, `{s('recip_seed')}` (~8.5-bit 1/ra), `{s('rsqrt_seed')}` (~8.5-bit 1/sqrt(ra))",
        f"- 2-operand raw integer: `{s('iand')}`, `{s('ior')}`, `{s('ixor')}`, `{s('iadd')}`, `{s('isub')}`, `{s('ishl')}`, `{s('ishr')}`, `{s('icmplt')}`, `{s('imul')}`",
        f"- Augmented exact addition: `{s('augadd')} rd, ra, rb` (roundTiesTowardZero sum), `{s('augerr')} rd, ra, rb` (exact rounding error ra+rb-augadd)",
        "",
        "## Control Instructions",
        f"- `{s('repeat')} N` ... `{s('endrep')}` (bounded loop; no `{s('halt')}` or `{s('actall')}` inside)",
        f"- `{s('deposit')} rA`, `{s('setact')} rA`, `{s('actall')}`, `{s('halt')}`",
        f"- `{s('stl')} rA, SLOT` / `{s('ldl')} rD, SLOT` / `{s('stx')} rA, rB [, STEP]` / `{s('ldx')} rD, rB [, STEP]`",
        f"- `{s('quiet')}` ... `{s('endquiet')}` / `{s('raise')} rA`",
    ]

    if spec.tier in ("A+", "B", "C"):
        sections += [
            "",
            "## ALU Opcode Dictionary (Surface Token -> Operation)",
            _format_mapping_table([(s(tok), tok) for tok in CFTA_ALU_OPS], "Surface mnemonic", "Operation"),
        ]
    if spec.tier in ("A+", "C"):
        sections += [
            "",
            "## Control, Directive & Type Dictionary (Surface Token -> Role)",
            _format_mapping_table(
                [(s(tok), tok) for tok in (*CFTA_DIRECTIVES, *CFTA_CTRL_OPS, *CFTA_FORMATS, *CFTA_ROUNDS)],
                "Surface token",
                "Assembler role",
            ),
        ]
    if spec.tier == "D":
        rows = []
        for a, b in CFTA_PERMUTED_PAIRS:
            rows.append((a, _CFTA_CANONICAL_GLOSS[b]))
            rows.append((b, _CFTA_CANONICAL_GLOSS[a]))
        sections += [
            "",
            "## Tier D Semantic Permutation Table (Surface Mnemonic -> Executed Operation)",
            "Note: The spec sections above already reflect these Tier D meanings; this table summarizes the exact same mapping (do NOT apply the swap twice).",
            _format_mapping_table(rows, "Write this Tier-D surface token", "Operation actually executed"),
        ]

    sections += [
        "",
        "## Examples",
        "Example 1 (2*a + b):",
        f"```cfta\n{ex1}\n```",
        "",
        "Example 2 (indexed scratch loop summing 4 copies of r0):",
        f"```cfta\n{ex2}\n```",
    ]
    return "\n".join(sections) + "\n"


def system_prompt_for(tier: str | TierSpec, language: str) -> str:
    """Build the versioned system prompt for `(tier, language)`."""
    spec = resolve_tier_spec(tier, language)
    if spec.language == "cftl":
        return (
            f"You are an expert formal-methods and numerical software engineer writing programs in "
            f"CFTL (.cftl) under Tier {spec.tier} ({spec.name}).\n"
            f"Follow the specification below strictly. Output your final program inside a single "
            f"```cftl ... ``` code block.\n\n"
            + cftl_spec_for_tier(spec)
        )
    return (
        f"You are an expert numerical algorithms and assembly engineer writing programs in "
        f"CFTA (.cfta) under Tier {spec.tier} ({spec.name}).\n"
        f"Follow the specification below strictly. Output your final program inside a single "
        f"```cfta ... ``` code block.\n\n"
        + cfta_spec_for_tier(spec)
    )


def prompt_bundle_sha256() -> str:
    """Deterministic SHA-256 over the four core (tier, language) system prompts (A/B/C/D)."""
    h = hashlib.sha256()
    h.update(PROMPT_VERSION.encode("utf-8"))
    for tier in TIER_IDS:
        for lang in LANGUAGES:
            h.update(f"\n==={tier}:{lang}===\n".encode("utf-8"))
            h.update(system_prompt_for(tier, lang).encode("utf-8"))
    return h.hexdigest()


def prompt_sha256_by_tier() -> dict[str, dict[str, str]]:
    """Deterministic SHA-256 per tier and language across ALL_TIER_IDS (including A+)."""
    out: dict[str, dict[str, str]] = {}
    for tier in ALL_TIER_IDS:
        out[tier] = {}
        for lang in LANGUAGES:
            txt = f"{PROMPT_VERSION}\n{system_prompt_for(tier, lang)}"
            out[tier][lang] = hashlib.sha256(txt.encode("utf-8")).hexdigest()
    return out
