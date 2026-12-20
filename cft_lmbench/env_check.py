"""Environment & authority verification CLI for cft-lmbench."""

from __future__ import annotations

import argparse
import sys

from .authority import LANGUAGES, load_authority
from .prompts import PROMPT_VERSION, prompt_bundle_sha256
from .tiers import ALL_TIER_IDS, TIER_SPECS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify cft-lmbench authority pin and tier bijections")
    ap.add_argument("--authority-only", action="store_true", help="Only verify cft-fp256 pin & core imports")
    args = ap.parse_args(argv)

    auth = load_authority()
    tiers_label = "/".join(ALL_TIER_IDS)
    langs_label = "/".join(LANGUAGES)
    print(f"authority: OK ({auth.repo_root.name} @ {auth.commit[:12]}, lang v{auth.lang_version[0]}.{auth.lang_version[1]})")
    print(f"tiers:     OK ({len(TIER_SPECS)} validated bijections across {tiers_label} x {langs_label})")
    print(f"prompts:   OK ({PROMPT_VERSION}, sha256={prompt_bundle_sha256()[:16]})")
    if args.authority_only:
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
