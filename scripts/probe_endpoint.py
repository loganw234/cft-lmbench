#!/usr/bin/env python3
"""Quick 1-call endpoint & reasoning-format probe across one or more models."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cft_lmbench.eval.runner_api import _chat_completion_http
from cft_lmbench.extract import probe_reasoning_format


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key-env", default="OPENCODE_API_KEY")
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    key = os.environ.get(args.api_key_env, "") if args.api_key_env else ""
    for m in args.models:
        try:
            r = _chat_completion_http(
                base_url=args.base_url,
                api_key=key,
                model=m,
                system_prompt="Reply with ONLY a single fenced ```cftl\nsystem ok\n``` code block.",
                user_prompt="Output the program.",
                max_tokens=args.max_tokens,
                temperature=0.0,
                timeout_s=45.0,
            )
            p = probe_reasoning_format(
                r["content"],
                expected_lang="cftl",
                reasoning_text=r["reasoning_content"],
                finish_reason=r["finish_reason"],
            )
            preview = r["content"].replace("\n", "\\n")[:70]
            print(
                f"OK  {m:22s} status={p.status:16s} fmt={p.format_name:14s} "
                f"lat={r['latency_s']:5.2f}s finish={str(r['finish_reason']):6s} "
                f"reas={bool(r['reasoning_content'])} content={preview!r}"
            )
        except Exception as exc:
            body = ""
            if hasattr(exc, "read"):
                try:
                    body = " | " + exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
            print(f"ERR {m:22s} {type(exc).__name__}: {exc}{body}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
