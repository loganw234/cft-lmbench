"""CLI entry point for `python -B -m cft_lmbench.rocrate`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from .audits import parse_and_validate_audit
from .builder import build_crate, register_audits, validate_crate
from .schema import (
    AuthorMetadata,
    CrateError,
    DEFAULT_AUTHOR_EMAILS,
    DEFAULT_AUTHOR_NAME,
    DEFAULT_AUTHOR_ORCID,
    DEFAULT_CRATE_VERSION,
    DEFAULT_RELEASE_BASE_URL,
)


def _author_from_args(args: argparse.Namespace) -> AuthorMetadata:
    emails = tuple(args.author_email) if getattr(args, "author_email", None) else DEFAULT_AUTHOR_EMAILS
    return AuthorMetadata(
        name=getattr(args, "author_name", DEFAULT_AUTHOR_NAME),
        orcid=getattr(args, "author_orcid", DEFAULT_AUTHOR_ORCID),
        emails=emails,
        affiliation=getattr(args, "author_affiliation", None),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m cft_lmbench.rocrate",
        description="Build, validate, and register external audits for cft-lmbench RO-Crate 1.2 packages.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # build
    pb = sub.add_parser("build", help="Assemble, seal, and validate a cft-lmbench RO-Crate 1.2 package.")
    pb.add_argument("--out-dir", type=Path, required=True, help="Output RO-Crate directory.")
    pb.add_argument("--repo-dir", type=Path, default=None, help="Source cft-lmbench git repository.")
    pb.add_argument("--cft-fp256-dir", type=Path, default=None, help="Pinned cft-fp256 git repository.")
    pb.add_argument("--runs-dir", type=Path, default=None, help="Directory of archived runs/ to compress.")
    pb.add_argument(
        "--profile",
        choices=("audit", "full"),
        default="audit",
        help="Crate profile: 'audit' (lightweight, external model links) or 'full' (bundles --model-archive files).",
    )
    pb.add_argument(
        "--model-archive",
        type=Path,
        action="append",
        default=[],
        help="Optional model/adapter .tar.gz archive (copied in full profile; linked by SHA-256 in audit profile).",
    )
    pb.add_argument("--version", default=DEFAULT_CRATE_VERSION, help="Crate semantic version.")
    pb.add_argument("--date-published", default=None, help="ISO-8601 publication date (YYYY-MM-DD).")
    pb.add_argument("--doi", default=None, help="Optional DOI URL.")
    pb.add_argument("--release-base-url", default=DEFAULT_RELEASE_BASE_URL, help="External release base URL.")
    pb.add_argument("--author-name", default=DEFAULT_AUTHOR_NAME)
    pb.add_argument("--author-orcid", default=DEFAULT_AUTHOR_ORCID)
    pb.add_argument("--author-email", action="append", default=None)
    pb.add_argument("--author-affiliation", default=None)
    pb.add_argument("--add-audit", type=Path, action="append", default=[], help="Extra *.audit.md to register.")
    pb.add_argument("--zip", action="store_true", help="Also write sibling <out-dir>.zip.")
    pb.add_argument("--allow-dirty", action="store_true", help="Allow building from a repo with uncommitted changes.")
    pb.add_argument("--skip-roc-validator", action="store_true", help="Skip official roc-validator check.")

    # validate
    pv = sub.add_parser("validate", help="Mechanically verify an existing RO-Crate directory.")
    pv.add_argument("crate_dir", type=Path, help="Path to RO-Crate directory.")
    pv.add_argument("--allow-stale-audits", action="store_true")
    pv.add_argument("--skip-roc-validator", action="store_true")
    pv.add_argument("--check-remote-urls", action="store_true")

    # verify-audit
    pva = sub.add_parser("verify-audit", help="Strictly validate a single *.audit.md file against a crate.")
    pva.add_argument("audit_file", type=Path)
    pva.add_argument("--crate-dir", type=Path, required=True)
    pva.add_argument("--allow-stale", action="store_true")

    # register-audits
    pr = sub.add_parser("register-audits", help="Validate and register audits/reports/*.audit.md into a crate.")
    pr.add_argument("crate_dir", type=Path)
    pr.add_argument("--add-audit", type=Path, action="append", default=[])
    pr.add_argument("--doi", default=None)
    pr.add_argument("--zip", action="store_true")
    pr.add_argument("--allow-stale", action="store_true")
    pr.add_argument("--skip-roc-validator", action="store_true")

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd == "build":
            kwargs = {
                "out_dir": args.out_dir,
                "cft_fp256_dir": args.cft_fp256_dir,
                "runs_dir": args.runs_dir,
                "model_archives": args.model_archive,
                "include_models": args.profile == "full",
                "make_zip": args.zip,
                "crate_version": args.version,
                "date_published": args.date_published,
                "author": _author_from_args(args),
                "doi": args.doi,
                "release_base_url": args.release_base_url,
                "allow_dirty": args.allow_dirty,
                "extra_audits": args.add_audit,
                "skip_roc_validator": args.skip_roc_validator,
            }
            if args.repo_dir is not None:
                kwargs["repo_dir"] = args.repo_dir
            res = build_crate(**kwargs)
        elif args.cmd == "validate":
            res = validate_crate(
                args.crate_dir,
                allow_stale_audits=args.allow_stale_audits,
                skip_roc_validator=args.skip_roc_validator,
                check_remote_urls=args.check_remote_urls,
            )
        elif args.cmd == "verify-audit":
            parsed = parse_and_validate_audit(
                args.audit_file, args.crate_dir, allow_stale=args.allow_stale
            )
            res = {
                "ok": True,
                "audit_id": parsed.audit_id,
                "overall_verdict": parsed.overall_verdict,
                "reproducibility_verdict": parsed.frontmatter["reproducibility_verdict"],
                "severity_counts": parsed.severity_counts,
                "sha256": parsed.sha256,
            }
        elif args.cmd == "register-audits":
            res = register_audits(
                args.crate_dir,
                add_audits=args.add_audit,
                make_zip=args.zip,
                doi=args.doi,
                allow_stale=args.allow_stale,
                skip_roc_validator=args.skip_roc_validator,
            )
        else:
            parser.error(f"Unknown command: {args.cmd}")
            return 2
    except CrateError as exc:
        print(
            json.dumps({"ok": False, "error_code": exc.code, "message": str(exc)}, indent=2),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
