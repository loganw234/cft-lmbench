"""Authority-backed structural and live-opcode requirement guards for cft-lmbench.

Ported from cft-llm-v1.0.8-audit (hardened across 8 adversarial audit rounds):
- Exact backward data-flow live-opcode slice over pinned `auth.asm.decode`,
  respecting `OP_FIELDS`, `SLOT_MASK`, `step_of`, CORE-V `rd == rb` step-discard,
  forward fixed-point `setact`/`actall` predication, and reachable `repeat trip >= 2`.
- Fail-closed dynamic opcode-group ablation (`requirement-vacuous-op` /
  `requirement-ablation-inconclusive`) verifying that every mandated opcode group
  materially affects execution on the task's test lanes.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Callable, Sequence

from .authority import Authority


@dataclass(frozen=True)
class CftaRequirements:
    """Explicit structural / live-opcode requirements for a .cfta benchmark task."""

    required_live_op_groups: tuple[frozenset[str], ...] = ()
    required_reachable_ops: tuple[frozenset[str], ...] = ()
    forbidden_live_ops: frozenset[str] = frozenset()
    require_scratch_in_loop: bool = False
    require_live_in_quiet: bool = False
    min_loop_depth: int = 0
    require_ops_in_loop: tuple[frozenset[str], ...] = ()
    passthrough_ablation: bool = False
    dynamic_ablation: bool = True


def _decode_cfta_insns(auth: Authority, img: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, word in enumerate(img.insns):
        d = auth.asm.decode(word)
        mnemonic = auth.asm.CTRL_NAMES[d["op"]] if d["ctrl"] else auth.asm.OP_NAMES[d["op"]]
        out.append({"idx": idx, "mnemonic": mnemonic, "d": d})
    return out


def _compute_cfta_loop_ranges(decoded: list[dict[str, Any]]) -> list[tuple[int, int]]:
    stack: list[int] = []
    ranges: list[tuple[int, int]] = []
    for item in decoded:
        m = item["mnemonic"]
        if m == "repeat":
            stack.append(item["idx"])
        elif m == "endrep" and stack:
            ranges.append((stack.pop(), item["idx"]))
    return ranges


def analyze_cfta_liveness(
    auth: Authority,
    img: Any,
) -> tuple[set[str], set[int], set[int], set[str], list[tuple[int, int]]]:
    """Compute backward live-opcode slice and reachable mnemonics via pinned `auth.asm`.

    Returns `(live_mnemonics, live_insns, live_scratch_insns, reachable_mnemonics, loop_ranges)`.
    """
    decoded = _decode_cfta_insns(auth, img)
    loop_ranges = _compute_cfta_loop_ranges(decoded)
    n = len(decoded)

    op_fields_map = getattr(auth.asm, "OP_FIELDS", {})
    slot_mask = int(getattr(auth.asm, "SLOT_MASK", 0x00FFFFFF))
    step_of_fn = getattr(auth.asm, "step_of", None)

    reads_regs: list[set[int]] = []
    writes_regs: list[set[int]] = []
    stx_ra_regs: list[int | None] = []
    stx_rb_regs: list[int | None] = []
    has_rb_step: list[bool] = []

    for item in decoded:
        d = item["d"]
        m = item["mnemonic"]
        rset: set[int] = set()
        wset: set[int] = set()
        stx_ra: int | None = None
        stx_rb: int | None = None
        rb_step = False
        if not d["ctrl"]:
            wset.add(int(d["rd"]))
            used_fields = op_fields_map.get(int(d["op"]), ("ra", "rb", "rc"))
            for fname, (reg_idx, is_const) in zip(("ra", "rb", "rc"), auth.asm.sources(d)):
                if fname in used_fields and not is_const:
                    rset.add(int(reg_idx))
        else:
            if m in ("deposit", "setact", "raise"):
                rset.add(int(d["ra"]))
            elif m == "stl":
                rset.add(int(d["ra"]))
            elif m == "ldl":
                wset.add(int(d["rd"]))
            elif m == "stx":
                stx_ra = int(d["ra"])
                stx_rb = int(d["rb"])
                step_val = int(step_of_fn(d)) if step_of_fn is not None else int(d["imm"])
                if step_val != 0:
                    rb_step = True
                    wset.add(stx_rb)
                rset.add(stx_rb)
            elif m == "ldx":
                rd_i = int(d["rd"])
                rb_i = int(d["rb"])
                wset.add(rd_i)
                rset.add(rb_i)
                step_val = int(step_of_fn(d)) if step_of_fn is not None else int(d["imm"])
                if step_val != 0 and rd_i != rb_i:
                    rb_step = True
                    wset.add(rb_i)
            elif m in ("augadd", "augerr"):
                wset.add(int(d["rd"]))
                if not d["ka"]:
                    rset.add(int(d["ra"]))
                if not d["kb"]:
                    rset.add(int(d["rb"]))
        reads_regs.append(rset)
        writes_regs.append(wset)
        stx_ra_regs.append(stx_ra)
        stx_rb_regs.append(stx_rb)
        has_rb_step.append(rb_step)

    loop_by_lo = {lo: hi for lo, hi in loop_ranges}
    loop_by_hi = {hi: lo for lo, hi in loop_ranges}

    succs: list[list[int]] = [[] for _ in range(n)]
    for k, item in enumerate(decoded):
        m = item["mnemonic"]
        if m == "halt":
            succs[k] = []
        elif m == "repeat" and k in loop_by_lo:
            hi = loop_by_lo[k]
            trip = int(item["d"]["imm"])
            if trip <= 0:
                if hi + 1 < n:
                    succs[k] = [hi + 1]
            elif k + 1 < n:
                succs[k] = [k + 1]
        elif m == "endrep" and k in loop_by_hi:
            lo = loop_by_hi[k]
            trip = int(decoded[lo]["d"]["imm"])
            outs: list[int] = []
            if trip >= 2 and lo + 1 < n:
                outs.append(lo + 1)
            if k + 1 < n:
                outs.append(k + 1)
            succs[k] = outs
        elif k + 1 < n:
            succs[k] = [k + 1]

    reachable = [False] * n
    if n > 0:
        stack_r = [0]
        reachable[0] = True
        while stack_r:
            cur = stack_r.pop()
            for nxt in succs[cur]:
                if not reachable[nxt]:
                    reachable[nxt] = True
                    stack_r.append(nxt)

    is_predicated = [False] * n
    pred_changed = True
    while pred_changed:
        pred_changed = False
        for k in range(n):
            if not reachable[k]:
                continue
            m = decoded[k]["mnemonic"]
            if m == "setact":
                out_pred = True
            elif m == "actall":
                out_pred = False
            else:
                out_pred = is_predicated[k]
            if out_pred:
                for nxt in succs[k]:
                    if not is_predicated[nxt]:
                        is_predicated[nxt] = True
                        pred_changed = True

    SCRATCH_TOK = -1
    ACT_TOK = -2

    def _slot_tok(idx: int) -> int:
        return -(100 + (int(decoded[idx]["d"]["imm"]) & slot_mask))

    live_in: list[set[int]] = [set() for _ in range(n)]
    live_out: list[set[int]] = [set() for _ in range(n)]
    live_insns: set[int] = set()
    live_scratch_insns: set[int] = set()

    changed = True
    while changed:
        changed = False
        for k in range(n - 1, -1, -1):
            if not reachable[k]:
                continue
            out_set: set[int] = set()
            for nxt in succs[k]:
                out_set.update(live_in[nxt])
            if out_set != live_out[k]:
                live_out[k] = out_set
                changed = True

            m = decoded[k]["mnemonic"]
            k_is_live = False
            k_scratch_live = False
            if m == "deposit":
                k_is_live = True
            elif m == "setact":
                k_is_live = ACT_TOK in out_set
            elif m == "stl":
                stok = _slot_tok(k)
                k_scratch_live = (stok in out_set) or (SCRATCH_TOK in out_set)
                k_is_live = k_scratch_live
            elif m == "stx":
                k_scratch_live = (SCRATCH_TOK in out_set) or any(tok <= -100 for tok in out_set)
                step_live = has_rb_step[k] and (stx_rb_regs[k] in out_set)
                k_is_live = k_scratch_live or step_live
            elif m == "ldl":
                k_scratch_live = bool(writes_regs[k] & out_set)
                k_is_live = k_scratch_live
            elif m == "ldx":
                rd_i = int(decoded[k]["d"]["rd"])
                rb_i = int(decoded[k]["d"]["rb"])
                k_scratch_live = rd_i in out_set
                step_live = has_rb_step[k] and (rb_i in out_set)
                k_is_live = k_scratch_live or step_live
            elif writes_regs[k]:
                k_is_live = bool(writes_regs[k] & out_set)

            if k_is_live and k not in live_insns:
                live_insns.add(k)
                changed = True
            if k_scratch_live and k not in live_scratch_insns:
                live_scratch_insns.add(k)
                changed = True

            if m == "actall":
                new_in = out_set - {ACT_TOK}
            elif m == "setact":
                if k_is_live:
                    killed = {ACT_TOK} if not is_predicated[k] else set()
                    new_in = (out_set - killed) | reads_regs[k]
                    if is_predicated[k]:
                        new_in.add(ACT_TOK)
                else:
                    new_in = set(out_set)
            elif m == "stx" and k_is_live:
                killed = set(writes_regs[k]) if not is_predicated[k] else set()
                uses = set(reads_regs[k])
                if k_scratch_live and stx_ra_regs[k] is not None:
                    uses.add(stx_ra_regs[k])
                if is_predicated[k]:
                    uses.add(ACT_TOK)
                new_in = (out_set - killed) | uses
            elif m == "ldx" and k_is_live:
                killed = set(writes_regs[k]) if not is_predicated[k] else set()
                uses = set(reads_regs[k])
                if k_scratch_live:
                    uses.add(SCRATCH_TOK)
                if is_predicated[k]:
                    uses.add(ACT_TOK)
                new_in = (out_set - killed) | uses
            elif k_is_live:
                killed = set(writes_regs[k]) if not is_predicated[k] else set()
                if m == "stl" and not is_predicated[k]:
                    killed.add(_slot_tok(k))
                uses = set(reads_regs[k])
                if m == "ldl":
                    uses.add(_slot_tok(k))
                if is_predicated[k] and m not in ("repeat", "endrep", "halt", "quiet", "endquiet"):
                    uses.add(ACT_TOK)
                new_in = (out_set - killed) | uses
            else:
                new_in = set(out_set)

            if new_in != live_in[k]:
                live_in[k] = new_in
                changed = True

    for lo, hi in loop_ranges:
        if reachable[lo] and int(decoded[lo]["d"]["imm"]) >= 2:
            if any(k in live_insns for k in range(lo + 1, hi)):
                live_insns.add(lo)
                live_insns.add(hi)

    live_mnemonics = {decoded[i]["mnemonic"] for i in live_insns}
    reachable_mnemonics = {decoded[i]["mnemonic"] for i in range(n) if reachable[i]}
    return live_mnemonics, live_insns, live_scratch_insns, reachable_mnemonics, loop_ranges


def _build_ablated_program(
    auth: Authority,
    img: Any,
    decoded: list[dict[str, Any]],
    grp: frozenset[str],
) -> Any | None:
    """Ablate every instruction in `grp`.

    For ALU / augmented-addition instructions that write a destination register `rd`,
    replace with `ixor rd, rd, rd` (zeroing `rd` under the active-lane mask, R1-05)
    rather than deleting, so idiomatic temp-register reuse across equal-valued shifts
    (e.g. `ishl` + `ishr` on `cfta_num_20_bit_scale_diff`) cannot suffer false positives.
    For control instructions (`repeat`/`endrep`, `setact`, `stl`, `stx`, `ldl`, `ldx`),
    delete the instruction (plus matching `endrep` if `repeat` in `grp`) and strip empty loops.
    """
    drop_mnems = set(grp)
    if "repeat" in drop_mnems:
        drop_mnems.add("endrep")
    ixor_op = auth.asm.OP_BY_NAME["ixor"]
    kept: list[tuple[str, int]] = []
    for i in range(len(decoded)):
        mnem = decoded[i]["mnemonic"]
        if mnem in drop_mnems:
            d = decoded[i]["d"]
            if (not d["ctrl"]) or mnem in ("augadd", "augerr"):
                rd = int(d["rd"])
                kept.append(("ixor", auth.asm.encode(ixor_op, rd=rd, ra=rd, rb=rd, ctrl=False)))
            continue
        kept.append((mnem, img.insns[i]))
    stripped = True
    while stripped:
        stripped = False
        out: list[tuple[str, int]] = []
        i = 0
        while i < len(kept):
            if i + 1 < len(kept) and kept[i][0] == "repeat" and kept[i + 1][0] == "endrep":
                i += 2
                stripped = True
            else:
                out.append(kept[i])
                i += 1
        kept = out
    if not kept:
        return None
    ab_img = auth.asm.Image(
        img.fmt,
        [w for _, w in kept],
        consts=img.consts,
        max_deposits=img.max_deposits,
        flags=img.flags,
        scratch_depth=img.scratch_depth,
        scratch_io=img.scratch_io,
    )
    try:
        return auth.seq.Program.from_bytes(ab_img.to_bytes(), scratch_depth=ab_img.scratch_depth)
    except auth.seq.ProgramError:
        return None


def _compute_cfta_quiet_ranges(decoded: list[dict[str, Any]]) -> list[tuple[int, int]]:
    stack: list[int] = []
    ranges: list[tuple[int, int]] = []
    for item in decoded:
        m = item["mnemonic"]
        if m == "quiet":
            stack.append(item["idx"])
        elif m == "endquiet" and stack:
            ranges.append((stack.pop(), item["idx"]))
    return ranges


def _build_passthrough_ablated_program(
    auth: Authority,
    img: Any,
    decoded: list[dict[str, Any]],
    grp: frozenset[str],
    *,
    operand_slot: int = 0,
) -> Any | None:
    """Replace ALU ops in `grp` with bit-exact passthrough copy `select rd, src, src, src`.

    Defeats identity-op cheats like `ior r4, r3, r31` (A1-05) where deleting `ior` leaves
    `r4 = 0`, yet replacing `ior` with a direct copy of `r3` leaves deposits bit-identical.
    """
    select_op = auth.asm.OP_BY_NAME["select"]
    op_fields_map = getattr(auth.asm, "OP_FIELDS", {})
    new_insns: list[int] = []
    replaced_any = False

    for i, item in enumerate(decoded):
        d = item["d"]
        if item["mnemonic"] not in grp or d["ctrl"]:
            new_insns.append(img.insns[i])
            continue
        used_fields = op_fields_map.get(int(d["op"]), ("ra", "rb", "rc"))
        srcs = list(auth.asm.sources(d))
        field_srcs = [
            (reg_idx, is_const)
            for fname, (reg_idx, is_const) in zip(("ra", "rb", "rc"), srcs)
            if fname in used_fields
        ]
        if operand_slot >= len(field_srcs):
            return None
        src_idx, is_const = field_srcs[operand_slot]
        if is_const:
            # Constant passthrough can't be encoded trivially if kx; skip this slot cleanly.
            return None
        copy_word = auth.asm.encode(
            select_op,
            rd=int(d["rd"]),
            ra=int(src_idx),
            rb=int(src_idx),
            rc=int(src_idx),
            ctrl=False,
        )
        new_insns.append(copy_word)
        replaced_any = True

    if not replaced_any:
        return None
    ab_img = auth.asm.Image(
        img.fmt,
        new_insns,
        consts=img.consts,
        max_deposits=img.max_deposits,
        flags=img.flags,
        scratch_depth=img.scratch_depth,
        scratch_io=img.scratch_io,
    )
    try:
        return auth.seq.Program.from_bytes(ab_img.to_bytes(), scratch_depth=ab_img.scratch_depth)
    except auth.seq.ProgramError:
        return None


def check_cfta_requirements(
    auth: Authority,
    img: Any,
    req: CftaRequirements,
    *,
    a_bits: Sequence[int],
    b_bits: Sequence[int],
    c_bits: Sequence[int],
    orig_res: Any,
    insn_budget: int = 200_000,
) -> tuple[bool, str | None, str]:
    """Validate explicit .cfta prompt requirements via static backward slicing & dynamic ablation."""
    if not (
        req.required_live_op_groups
        or req.required_reachable_ops
        or req.forbidden_live_ops
        or req.require_scratch_in_loop
        or req.require_live_in_quiet
        or req.min_loop_depth > 0
        or req.require_ops_in_loop
    ):
        return True, None, ""

    live_ops, live_indices, live_scratch_indices, reachable_ops, loop_ranges = analyze_cfta_liveness(auth, img)
    decoded = _decode_cfta_insns(auth, img)

    # Exempt identity register-copy `select rd, r, r, r` from forbidden_live_ops (R1-08)
    effective_live_ops: set[str] = set()
    for idx in live_indices:
        item = decoded[idx]
        m = item["mnemonic"]
        d = item["d"]
        if m == "select" and (not d["ka"]) and (not d["kb"]) and int(d["ra"]) == int(d["rb"]):
            continue
        effective_live_ops.add(m)
    bad_forbidden = effective_live_ops & req.forbidden_live_ops
    if bad_forbidden:
        return (
            False,
            "requirement-forbidden-op",
            f"prompt forbids live substitute opcode(s) {sorted(bad_forbidden)}",
        )

    for grp in req.required_reachable_ops:
        if not (reachable_ops & grp):
            return (
                False,
                "requirement-missing-op",
                f"reachable program uses none of required opcode group {sorted(grp)}",
            )

    for grp in req.required_live_op_groups:
        if not (live_ops & grp):
            return (
                False,
                "requirement-missing-live-op",
                f"live output slice uses none of required opcode group {sorted(grp)} "
                f"(live ops: {sorted(live_ops)})",
            )

    if req.require_scratch_in_loop:
        found_in_loop = any(
            int(decoded[lo]["d"]["imm"]) >= 2
            and any(lo < k < hi for k in live_scratch_indices)
            for lo, hi in loop_ranges
        )
        if not found_in_loop:
            return (
                False,
                "requirement-scratch-in-loop",
                "prompt requires live scratch access inside a repeat loop (trip >= 2)",
            )

    if req.require_live_in_quiet:
        quiet_ranges = _compute_cfta_quiet_ranges(decoded)
        found_in_quiet = any(
            any(lo < k < hi for k in live_indices) for lo, hi in quiet_ranges
        )
        if not found_in_quiet:
            return (
                False,
                "requirement-quiet-empty",
                "prompt requires at least one live computation inside quiet..endquiet",
            )

    if req.min_loop_depth >= 2:
        live_loops = [
            (lo, hi)
            for lo, hi in loop_ranges
            if int(decoded[lo]["d"]["imm"]) >= 2 and lo in live_indices
        ]
        max_depth = 0
        for lo, hi in live_loops:
            depth = 1 + sum(1 for o_lo, o_hi in live_loops if o_lo < lo and hi < o_hi)
            max_depth = max(max_depth, depth)
        if max_depth < req.min_loop_depth:
            return (
                False,
                "requirement-loop-nesting",
                f"prompt requires nested live repeat loops of depth >= {req.min_loop_depth} (got {max_depth})",
            )

    for grp in req.require_ops_in_loop:
        found_op = any(
            int(decoded[lo]["d"]["imm"]) >= 2
            and any(lo < k < hi and decoded[k]["mnemonic"] in grp for k in live_indices)
            for lo, hi in loop_ranges
        )
        if not found_op:
            return (
                False,
                "requirement-op-in-loop",
                f"prompt requires live {sorted(grp)} inside a repeat loop (trip >= 2)",
            )

    if req.dynamic_ablation and req.required_live_op_groups:
        if orig_res is None or orig_res.status != 0:
            return (
                False,
                "requirement-ablation-inconclusive",
                "original program did not exit cleanly (status != 0) for dynamic ablation",
            )
        has_store_group = any(g <= frozenset({"stl", "stx"}) for g in req.required_live_op_groups)
        for grp in req.required_live_op_groups:
            if has_store_group and grp <= frozenset({"ldl", "ldx"}):
                continue
            ab_candidates: list[tuple[str, Any]] = []
            ab_del = _build_ablated_program(auth, img, decoded, grp)
            if ab_del is not None:
                ab_candidates.append(("deleting", ab_del))
            if req.passthrough_ablation:
                for slot in (0, 1):
                    ab_pt = _build_passthrough_ablated_program(auth, img, decoded, grp, operand_slot=slot)
                    if ab_pt is not None:
                        ab_candidates.append((f"replacing with operand[{slot}] passthrough", ab_pt))
            if not ab_candidates:
                return (
                    False,
                    "requirement-ablation-inconclusive",
                    f"could not construct valid ablated program for required opcode group {sorted(grp)}",
                )
            for mode_desc, ab_prog in ab_candidates:
                try:
                    ab_res = auth.seq.run(
                        ab_prog,
                        list(a_bits),
                        list(b_bits),
                        c=list(c_bits),
                        scratch_depth=img.scratch_depth,
                        insn_budget=insn_budget,
                    )
                except Exception as exc:
                    return (
                        False,
                        "requirement-ablation-inconclusive",
                        f"ablated execution failed ({type(exc).__name__}: {exc}) for required opcode group {sorted(grp)}",
                    )
                if (
                    ab_res.status == orig_res.status
                    and list(ab_res.counts) == list(orig_res.counts)
                    and list(ab_res.deposits) == list(orig_res.deposits)
                ):
                    return (
                        False,
                        "requirement-vacuous-op",
                        f"{mode_desc} required opcode group {sorted(grp)} left every deposit bit-identical across all {len(a_bits)} test lanes",
                    )

    return True, None, ""
