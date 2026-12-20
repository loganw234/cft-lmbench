"""Invertible token-level surface-language bijections for the four benchmark tiers.

Design invariants (HonestFramework §§1, 3, 4):
1. Every tier k in {"A", "B", "C", "D"} defines an exact, deterministic bijection
   T_k: Canonical <-> Surface_k on the vocabulary of .cftl and .cfta.
2. cft-lmbench NEVER reimplements a parser, compiler, or simulator: every candidate
   program in Tier k is validated for surface compliance, mapped back via T_k^-1 to
   canonical .cftl / .cfta, and judged by the pinned cft-fp256 authority.
3. On Tiers B and C, forbidden canonical tokens (e.g. `sin` in Tier B, `format` in
   Tier C) are refused loudly with code `canonical-token-leak`.
4. On Tier D, every swapped pair is an exact involution (self-inverse derangement
   with zero fixed points on the permuted subset and matching operand arity/fields).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
import re
from typing import Mapping

from .authority import LANGUAGES, TIER_IDS, TIER_NAMES

CONTROL_TIER_IDS: tuple[str, ...] = ("A+",)
ALL_TIER_IDS: tuple[str, ...] = (*TIER_IDS, *CONTROL_TIER_IDS)
ALL_TIER_NAMES: dict[str, str] = {**TIER_NAMES, "A+": "canonical-table"}


class TierTransformError(ValueError):
    """Base error for tier transformation failures."""

    code: str = "tier-transform-error"


class CanonicalTokenLeakError(TierTransformError):
    """Raised when a Tier B/C surface program uses forbidden canonical tokens."""

    code: str = "canonical-token-leak"

    def __init__(self, tier: str, language: str, leaked: tuple[str, ...]) -> None:
        self.tier = tier
        self.language = language
        self.leaked = leaked
        super().__init__(
            f"Tier {tier} ({language}) forbids canonical token(s): {', '.join(leaked)}"
        )


# ---------------------------------------------------------------------------
# Canonical vocabularies (grounded in cft-fp256 @ 6196267e, lang v1.4)
# ---------------------------------------------------------------------------

CFTL_BUILTINS: tuple[str, ...] = (
    "fma", "abs", "copysign", "min", "max", "minnum", "maxnum", "select", "sqrt",
    "exp", "expm1", "exp2", "log", "log1p", "log2",
    "sin", "cos", "tan", "atan", "asin", "acos", "atan2",
    "pow", "powr", "pown", "rootn", "compound",
)

CFTL_KEYWORDS: tuple[str, ...] = (
    "system", "format", "round", "state", "cyclic", "const", "param",
    "lane", "let", "d/dt", "next", "step", "for", "in",
    "expansion", "end", "tangent",
)

CFTL_FORMATS: tuple[str, ...] = ("fp32", "fp64", "fp128", "fp256")
CFTL_ROUNDS: tuple[str, ...] = ("rne", "rtz", "rdn", "rup", "rmm")
CFTL_INTEGRATORS: tuple[str, ...] = ("rk4", "euler", "stormer-verlet", "map")

CFTL_PERMUTED_PAIRS: tuple[tuple[str, str], ...] = (
    # Builtins (strictly matching arity)
    ("sin", "cos"),
    ("asin", "acos"),
    ("exp", "log"),
    ("expm1", "log1p"),
    ("exp2", "log2"),
    ("min", "max"),
    ("minnum", "maxnum"),
    ("pown", "rootn"),
    # Integrators & rounding modes
    ("rk4", "euler"),
    ("rdn", "rup"),
    # Comparison operators
    ("<", ">"),
    ("<=", ">="),
)

CFTA_ALU_OPS: tuple[str, ...] = (
    "fma", "add", "sub", "mul", "abs", "neg", "copysign",
    "min", "max", "minnum", "maxnum", "select",
    "cmplt", "cmple", "cmpeq",
    "iand", "ior", "ixor", "iadd", "isub", "ishl", "ishr", "icmplt", "imul",
    "recip_seed", "rsqrt_seed",
    "augadd", "augerr",
)

CFTA_CTRL_OPS: tuple[str, ...] = (
    "halt", "repeat", "endrep", "deposit", "setact", "actall",
    "stl", "ldl", "stx", "ldx", "quiet", "endquiet", "raise",
)

CFTA_DIRECTIVES: tuple[str, ...] = (
    ".format", ".deposits", ".const", ".reg", ".slot", ".scratch", ".bank",
)

CFTA_FORMATS: tuple[str, ...] = ("fp32", "fp64", "fp128", "fp256")
CFTA_ROUNDS: tuple[str, ...] = ("rne", "rtz", "rdn", "rup", "rmm")

CFTA_PERMUTED_PAIRS: tuple[tuple[str, str], ...] = (
    # All pairs share identical operand fields in cft_golden.asm.OP_FIELDS
    ("add", "sub"),
    ("min", "max"),
    ("minnum", "maxnum"),
    ("cmplt", "cmple"),
    ("iand", "ior"),
    ("iadd", "isub"),
    ("ishl", "ishr"),
    ("abs", "neg"),
    ("recip_seed", "rsqrt_seed"),
    # Rounding suffixes
    ("rdn", "rup"),
)


def _pair_map(pairs: tuple[tuple[str, str], ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for a, b in pairs:
        if a in out or b in out or a == b:
            raise ValueError(f"invalid permutation pair ({a!r}, {b!r})")
        out[a] = b
        out[b] = a
    return out


def _numbered_map(tokens: tuple[str, ...], prefix: str) -> dict[str, str]:
    return {tok: f"{prefix}{idx:02d}" for idx, tok in enumerate(tokens, start=1)}


@dataclass(frozen=True)
class TierSpec:
    """Complete, self-validating bijective specification for (tier, language)."""

    tier: str
    name: str
    language: str
    forward: Mapping[str, str]   # canonical -> surface
    inverse: Mapping[str, str]   # surface -> canonical
    forbidden_canonical: frozenset[str]  # canonical tokens illegal in surface form
    case_insensitive: bool

    def sha256(self) -> str:
        payload = json.dumps(
            {
                "tier": self.tier,
                "name": self.name,
                "language": self.language,
                "forward": dict(sorted(self.forward.items())),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


def _build_spec(tier: str, language: str) -> TierSpec:
    if tier not in ALL_TIER_IDS:
        raise ValueError(f"unknown tier {tier!r}; expected one of {ALL_TIER_IDS}")
    if language not in LANGUAGES:
        raise ValueError(f"unknown language {language!r}; expected one of {LANGUAGES}")

    fwd: dict[str, str] = {}
    if language == "cftl":
        if tier in ("A", "A+"):
            fwd = {}
        elif tier == "B":
            fwd.update(_numbered_map(CFTL_BUILTINS, "op_"))
        elif tier == "C":
            fwd.update(_numbered_map(CFTL_BUILTINS, "op_"))
            fwd.update(_numbered_map(CFTL_KEYWORDS, "kw_"))
            fwd.update(_numbered_map(CFTL_FORMATS, "ty_"))
            fwd.update(_numbered_map(CFTL_ROUNDS, "rm_"))
            fwd.update(_numbered_map(CFTL_INTEGRATORS, "int_"))
        elif tier == "D":
            fwd.update(_pair_map(CFTL_PERMUTED_PAIRS))
        case_ins = False
    else:  # cfta
        if tier in ("A", "A+"):
            fwd = {}
        elif tier == "B":
            fwd.update(_numbered_map(CFTA_ALU_OPS, "op_"))
        elif tier == "C":
            fwd.update(_numbered_map(CFTA_ALU_OPS, "op_"))
            fwd.update(_numbered_map(CFTA_CTRL_OPS, "ctl_"))
            fwd.update(_numbered_map(CFTA_DIRECTIVES, ".dir_"))
            fwd.update(_numbered_map(CFTA_FORMATS, "ty_"))
            fwd.update(_numbered_map(CFTA_ROUNDS, "rm_"))
        elif tier == "D":
            fwd.update(_pair_map(CFTA_PERMUTED_PAIRS))
        case_ins = True

    # Verify strict bijection: no two canonical tokens map to the same surface token.
    inv: dict[str, str] = {}
    for k, v in fwd.items():
        if v in inv:
            raise ValueError(
                f"bijection collision in Tier {tier} ({language}): {inv[v]!r} and {k!r} -> {v!r}"
            )
        inv[v] = k

    # Forbidden canonical tokens on B/C: tokens remapped out of the canonical set.
    # (On Tier D, permuted tokens are still valid surface tokens with swapped meanings.)
    forbidden = frozenset(k for k in fwd if k not in inv)

    return TierSpec(
        tier=tier,
        name=ALL_TIER_NAMES[tier],
        language=language,
        forward=fwd,
        inverse=inv,
        forbidden_canonical=forbidden,
        case_insensitive=case_ins,
    )


TIER_SPECS: dict[tuple[str, str], TierSpec] = {
    (t, lang): _build_spec(t, lang) for t in ALL_TIER_IDS for lang in LANGUAGES
}


def build_seeded_tier_spec(tier: str, language: str, seed: int) -> TierSpec:
    """Build an independently seeded bijection variant for B/C token-mapping robustness checks.

    Shuffles the `op_XX`/`kw_XX`/etc. index assignment deterministically under `seed` while
    preserving the exact vocabulary, arity, and strict bijectivity of Tier B or Tier C.
    """
    t = tier.upper()
    lang = language.lower()
    if t not in ("B", "C") or lang not in LANGUAGES:
        raise ValueError(f"seeded bijection variants are defined for Tiers B/C, got ({tier!r}, {language!r})")
    rng = random.Random(f"cft-lmbench:{t}:{lang}:{seed}")

    def _shuffled_numbered(tokens: tuple[str, ...], prefix: str) -> dict[str, str]:
        ids = [f"{prefix}{idx:02d}" for idx in range(1, len(tokens) + 1)]
        rng.shuffle(ids)
        return dict(zip(tokens, ids))

    fwd: dict[str, str] = {}
    if lang == "cftl":
        fwd.update(_shuffled_numbered(CFTL_BUILTINS, "op_"))
        if t == "C":
            fwd.update(_shuffled_numbered(CFTL_KEYWORDS, "kw_"))
            fwd.update(_shuffled_numbered(CFTL_FORMATS, "ty_"))
            fwd.update(_shuffled_numbered(CFTL_ROUNDS, "rm_"))
            fwd.update(_shuffled_numbered(CFTL_INTEGRATORS, "int_"))
        case_ins = False
    else:
        fwd.update(_shuffled_numbered(CFTA_ALU_OPS, "op_"))
        if t == "C":
            fwd.update(_shuffled_numbered(CFTA_CTRL_OPS, "ctl_"))
            fwd.update(_shuffled_numbered(CFTA_DIRECTIVES, ".dir_"))
            fwd.update(_shuffled_numbered(CFTA_FORMATS, "ty_"))
            fwd.update(_shuffled_numbered(CFTA_ROUNDS, "rm_"))
        case_ins = True

    inv = {v: k for k, v in fwd.items()}
    assert len(inv) == len(fwd)
    forbidden = frozenset(k for k in fwd if k not in inv)
    return TierSpec(
        tier=t,
        name=f"{ALL_TIER_NAMES[t]}-seed{seed}",
        language=lang,
        forward=fwd,
        inverse=inv,
        forbidden_canonical=forbidden,
        case_insensitive=case_ins,
    )


def get_tier_spec(tier: str, language: str) -> TierSpec:
    """Return the validated TierSpec for (tier, language)."""
    key = (tier.upper(), language.lower())
    if key not in TIER_SPECS:
        raise ValueError(f"unsupported (tier, language) = {key!r}")
    return TIER_SPECS[key]


# ---------------------------------------------------------------------------
# Tokenizers (lexical-only; preserves comments, whitespace, literals verbatim)
# ---------------------------------------------------------------------------

# .cftl code token regex (applied strictly before the first `;` comment on each line).
_CFTL_TOKEN_RE = re.compile(
    r"""
    (?P<hexnum>0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]+)?(?:[pP][+-]?[0-9]+)?)
    | (?P<decnum>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)
    | (?P<ddt>\bd/dt\b)
    | (?P<sv>\bstormer-verlet\b)
    | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    | (?P<op2><=|>=|==|\.\.)
    | (?P<op1>[<>])
    """,
    re.VERBOSE,
)

# .cfta code token regex (applied strictly before the first `;` comment on each line).
_CFTA_TOKEN_RE = re.compile(
    r"""
    (?P<hexnum>0[xX][0-9a-fA-F]+(?:\.[0-9a-fA-F]+)?(?:[pP][+-]?[0-9]+)?)
    | (?P<decnum>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)
    | (?P<directive>(?<!\w)\.[A-Za-z_][A-Za-z0-9_]*)
    | (?P<dotted>[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*)
    | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
    """,
    re.VERBOSE,
)


def _split_comment(line: str) -> tuple[str, str]:
    semi = line.find(";")
    if semi < 0:
        return line, ""
    return line[:semi], line[semi:]


def _transform_cftl_code(
    code: str,
    mapping: Mapping[str, str],
    forbidden: frozenset[str] | None,
) -> tuple[str, list[str]]:
    leaked: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        kind = match.lastgroup
        tok = match.group(0)
        if kind in ("hexnum", "decnum"):
            return tok
        if forbidden and tok in forbidden:
            leaked.append(tok)
        return mapping.get(tok, tok)

    return _CFTL_TOKEN_RE.sub(_repl, code), leaked


def _transform_cfta_code(
    code: str,
    mapping: Mapping[str, str],
    forbidden: frozenset[str] | None,
) -> tuple[str, list[str]]:
    leaked: list[str] = []

    def _map_word(word: str) -> str:
        low = word.lower()
        if forbidden and low in forbidden:
            leaked.append(low)
        return mapping.get(low, word)

    def _repl(match: re.Match[str]) -> str:
        kind = match.lastgroup
        tok = match.group(0)
        if kind in ("hexnum", "decnum"):
            return tok
        if kind == "directive":
            low = tok.lower()
            if forbidden and low in forbidden:
                leaked.append(low)
            return mapping.get(low, tok)
        if kind == "dotted":
            base, suffix = tok.split(".", 1)
            return f"{_map_word(base)}.{_map_word(suffix)}"
        return _map_word(tok)

    return _CFTA_TOKEN_RE.sub(_repl, code), leaked


def canonical_to_surface(source: str, tier: str, language: str) -> str:
    """Transform canonical .cftl / .cfta source into Tier `tier` surface syntax."""
    spec = get_tier_spec(tier, language)
    if not spec.forward:
        return source
    lines = source.splitlines(keepends=True)
    out: list[str] = []
    fn = _transform_cftl_code if spec.language == "cftl" else _transform_cfta_code
    for line in lines:
        code, comment = _split_comment(line)
        new_code, _ = fn(code, spec.forward, None)
        out.append(new_code + comment)
    return "".join(out)


def surface_to_canonical(
    source: str,
    tier: str,
    language: str,
    *,
    reject_canonical_leak: bool = True,
) -> str:
    """Transform Tier `tier` surface source back to canonical .cftl / .cfta.

    When `reject_canonical_leak` is True (default), raises CanonicalTokenLeakError
    if any forbidden canonical token appears in Tier B or Tier C code.
    """
    spec = get_tier_spec(tier, language)
    if not spec.inverse and not spec.forbidden_canonical:
        return source
    lines = source.splitlines(keepends=True)
    out: list[str] = []
    all_leaked: list[str] = []
    fn = _transform_cftl_code if spec.language == "cftl" else _transform_cfta_code
    forb = spec.forbidden_canonical if reject_canonical_leak else None
    for line in lines:
        code, comment = _split_comment(line)
        new_code, leaked = fn(code, spec.inverse, forb)
        all_leaked.extend(leaked)
        out.append(new_code + comment)
    if all_leaked:
        unique = tuple(dict.fromkeys(all_leaked))
        raise CanonicalTokenLeakError(spec.tier, spec.language, unique)
    return "".join(out)


def apply_single_pair_swap(
    source: str,
    pair: tuple[str, str],
    language: str,
) -> str:
    """Apply a single Tier-D swap pair `(a, b)` to code tokens (preserving comments/literals)."""
    lang = language.lower()
    if lang not in LANGUAGES:
        raise ValueError(f"unsupported language {language!r}")
    a, b = pair
    mapping = {a: b, b: a}
    fn = _transform_cftl_code if lang == "cftl" else _transform_cfta_code
    out: list[str] = []
    for line in source.splitlines(keepends=True):
        code, comment = _split_comment(line)
        new_code, _ = fn(code, mapping, None)
        out.append(new_code + comment)
    return "".join(out)


def present_tier_d_pairs(source: str, language: str) -> tuple[tuple[str, str], ...]:
    """Return all Tier-D permuted pairs that actually occur in `source` code tokens."""
    lang = language.lower()
    pairs = CFTL_PERMUTED_PAIRS if lang == "cftl" else CFTA_PERMUTED_PAIRS
    found: list[tuple[str, str]] = []
    for pair in pairs:
        if apply_single_pair_swap(source, pair, lang) != source:
            found.append(pair)
    return tuple(found)
