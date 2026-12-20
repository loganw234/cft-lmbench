"""CLI entrypoint for `python -m cft_lmbench.eval`."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

from ..authority import TIER_IDS, load_authority
from ..tiers import build_seeded_tier_spec
from .runner_api import run_api_eval, select_tasks
from .score_file import score_completions_file
from .stats import format_markdown_report, summarize_records


def _parse_csv(val: str | None) -> tuple[str, ...] | None:
    if not val:
        return None
    return tuple(x.strip() for x in val.split(",") if x.strip())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cft_lmbench.eval", description="Run or score cft-lmbench evaluations")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run evaluation against an OpenAI-compatible HTTP endpoint")
    p_run.add_argument("--base-url", required=True, help="API base URL (e.g. https://api.deepseek.com/v1)")
    p_run.add_argument("--model", required=True, help="API model name")
    p_run.add_argument("--label", default=None, help="Optional display label for summary/report (distinguishes e.g. think ON/OFF)")
    p_run.add_argument("--out-dir", required=True, help="Output directory for completions.jsonl, summary.json, report.md")
    p_run.add_argument("--api-key-env", default="DEEPSEEK_API_KEY", help="Env var holding API key (empty for keyless local)")
    p_run.add_argument("--tiers", default="A,B,C,D", help="Comma-separated tiers (default A,B,C,D)")
    p_run.add_argument("--difficulties", default=None, help="Optional comma-separated difficulties (L1,L2,L3,L4)")
    p_run.add_argument("--languages", default=None, help="Optional comma-separated languages (cftl,cfta)")
    p_run.add_argument("--families", default=None, help="Optional comma-separated families")
    p_run.add_argument("--limit-per-tier", type=int, default=None, help="Balanced stratified cap per tier (smoke tests)")
    p_run.add_argument("--samples", type=int, default=1, help="Samples per (tier, task)")
    p_run.add_argument("--max-tokens", type=int, default=8192)
    p_run.add_argument("--temperature", type=float, default=None, help="Sampling temperature (omit for default/reasoner)")
    p_run.add_argument("--seed", type=int, default=None, help="Optional base RNG seed (sends seed + sample_idx per request)")
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--system-mode", choices=("system", "user-prefix"), default="system", help="Prompt role mode ('user-prefix' merges spec into user message for templates that drop/disable system role)")
    p_run.add_argument("--think-format", default="auto", help="Reasoning format name (e.g. xml-think, xml-think-prefilled), 'auto', or 'none'")
    p_run.add_argument("--think-tags", nargs=2, metavar=("OPEN", "CLOSE"), default=None, help="Custom reasoning tags")
    p_run.add_argument("--expect-reasoning", action="store_true", help="Fail preflight if probe returns plain output with no reasoning trace")
    p_run.add_argument("--skip-probe", action="store_true")
    p_run.add_argument("--interactive", action="store_true")
    p_run.add_argument("--timeout", type=float, default=300.0)
    p_run.add_argument("--extra-body", default=None, help="Optional JSON object merged into API request payload")
    p_run.add_argument("--bijection-seed", type=int, default=None, help="Optional seed for randomized B/C bijections")

    p_exp = sub.add_parser("export-prompts", help="Export selected (tier, task) prompts to JSONL for offline/subagent runs")
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--tiers", default="A,B,C,D")
    p_exp.add_argument("--difficulties", default=None)
    p_exp.add_argument("--languages", default=None)
    p_exp.add_argument("--limit-per-tier", type=int, default=None)
    p_exp.add_argument("--bijection-seed", type=int, default=None, help="Optional seed for randomized B/C bijections")

    p_sc = sub.add_parser("score", help="Score raw completions JSONL and emit summary.json + report.md")
    p_sc.add_argument("--input", required=True)
    p_sc.add_argument("--out-dir", required=True)
    p_sc.add_argument("--model", required=True)
    p_sc.add_argument("--think-format", default="auto")
    p_sc.add_argument("--think-tags", nargs=2, metavar=("OPEN", "CLOSE"), default=None)
    p_sc.add_argument("--dedup-last", action="store_true")
    p_sc.add_argument("--bijection-seed", type=int, default=None)

    p_sum = sub.add_parser("summarize", help="Re-summarize an already-scored JSONL")
    p_sum.add_argument("--input", required=True)
    p_sum.add_argument("--model", required=True)

    args = ap.parse_args(argv)

    if args.cmd == "run":
        api_key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
        rf = tuple(args.think_tags) if args.think_tags else args.think_format
        tiers = tuple(t.upper() for t in (_parse_csv(args.tiers) or TIER_IDS))
        extra_body = json.loads(args.extra_body) if args.extra_body else None
        summary = run_api_eval(
            base_url=args.base_url,
            model=args.model,
            label=args.label,
            out_dir=Path(args.out_dir),
            api_key=api_key,
            tiers=tiers,
            difficulties=_parse_csv(args.difficulties),
            languages=_parse_csv(args.languages),
            families=_parse_csv(args.families),
            limit_per_tier=args.limit_per_tier,
            samples_per_task=args.samples,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
            workers=args.workers,
            system_mode=args.system_mode,
            reasoning_format=rf,
            expect_reasoning=args.expect_reasoning,
            skip_probe=args.skip_probe,
            interactive=args.interactive,
            timeout_s=args.timeout,
            extra_body=extra_body,
            bijection_seed=args.bijection_seed,
        )
        print("\n" + format_markdown_report(summary))
        return 0

    if args.cmd == "export-prompts":
        tiers = tuple(t.upper() for t in (_parse_csv(args.tiers) or TIER_IDS))
        items = select_tasks(
            tiers=tiers,
            difficulties=_parse_csv(args.difficulties),
            languages=_parse_csv(args.languages),
            limit_per_tier=args.limit_per_tier,
        )
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w", encoding="utf-8", newline="\n") as fh:
            for tier, task in items:
                t_arg = (
                    build_seeded_tier_spec(tier, task.language, seed=args.bijection_seed)
                    if (args.bijection_seed is not None and tier in ("B", "C"))
                    else tier
                )
                fh.write(json.dumps({
                    "tier": tier,
                    "task_id": task.task_id,
                    "language": task.language,
                    "family": task.family,
                    "difficulty": task.difficulty,
                    "bijection_seed": args.bijection_seed,
                    "system_prompt": task.system_prompt(t_arg),
                    "user_prompt": task.prompt,
                }) + "\n")
        print(f"wrote {len(items)} paired prompts to {out_p}")
        return 0

    if args.cmd == "score":
        rf = tuple(args.think_tags) if args.think_tags else args.think_format
        summary = score_completions_file(
            Path(args.input),
            out_dir=Path(args.out_dir),
            model_name=args.model,
            reasoning_format=rf,
            dedup_last=args.dedup_last,
            bijection_seed=args.bijection_seed,
        )
        print(format_markdown_report(summary))
        return 0

    if args.cmd == "summarize":
        recs = [json.loads(ln) for ln in Path(args.input).read_text(encoding="utf-8").splitlines() if ln.strip()]
        summary = summarize_records(recs, model_name=args.model, auth=load_authority())
        print(format_markdown_report(summary))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
