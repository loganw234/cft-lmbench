"""Self-contained static HTML human preview (`ro-crate-preview.html`) for cft-lmbench RO-Crate 1.2."""

from __future__ import annotations

import html
from typing import Any

from .audits import ParsedAuditReport
from .schema import AuthorMetadata, DEFAULT_REPO_URL, RO_CRATE_VERSION


def _fmt_bytes(n: int) -> str:
    val = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024.0 or unit == "GB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{n} B"


def render_preview_html(
    *,
    crate_version: str,
    crate_profile: str,
    date_published: str,
    author: AuthorMetadata,
    payload_manifest: dict[str, Any],
    registered_audits: list[ParsedAuditReport],
    results_overview: list[dict[str, Any]],
) -> str:
    e = html.escape
    rows_html = []
    for row in results_overview:
        rows_html.append(
            "<tr>"
            f"<td><code>{e(str(row.get('model', '')))}</code></td>"
            f"<td>{e(str(row.get('tier_a', '-')))}</td>"
            f"<td>{e(str(row.get('tier_b', '-')))}</td>"
            f"<td>{e(str(row.get('tier_c', '-')))}</td>"
            f"<td>{e(str(row.get('tier_d', '-')))}</td>"
            "</tr>"
        )
    results_table = (
        "<table><thead><tr><th>Model</th><th>Tier A (canonical)</th><th>Tier B (opaque-names)</th>"
        "<th>Tier C (opaque-tokens)</th><th>Tier D (permuted)</th></tr></thead><tbody>"
        + "".join(rows_html)
        + "</tbody></table>"
        if rows_html
        else "<p>No archived model summaries packaged yet.</p>"
    )

    audit_rows = []
    for a in registered_audits:
        aud = a.frontmatter["auditor"]
        audit_rows.append(
            "<tr>"
            f"<td><code>{e(a.audit_id)}</code></td>"
            f"<td>{e(aud['model_name'])} ({e(aud['provider'])})</td>"
            f"<td><strong>{e(a.overall_verdict)}</strong></td>"
            f"<td>{e(str(a.frontmatter['reproducibility_verdict']))}</td>"
            f"<td><code>{e(str(a.severity_counts))}</code></td>"
            f"<td><a href=\"{e(a.rel_posix)}\">{e(a.rel_posix)}</a></td>"
            "</tr>"
        )
    audits_html = (
        "<table><thead><tr><th>Audit ID</th><th>Auditor</th><th>Verdict</th><th>Reproducibility</th>"
        "<th>Findings</th><th>Report</th></tr></thead><tbody>"
        + "".join(audit_rows)
        + "</tbody></table>"
        if audit_rows
        else "<p>No registered external audit reports yet. See <a href=\"audits/AUDITOR_INSTRUCTIONS.md\">audits/AUDITOR_INSTRUCTIONS.md</a>.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>cft-lmbench RO-Crate {e(crate_version)} ({e(crate_profile)})</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; max-width: 980px; margin: 2rem auto; padding: 0 1rem; color: #1b1f23; line-height: 1.5; }}
  h1, h2 {{ border-bottom: 1px solid #d0d7de; padding-bottom: 0.3rem; }}
  code {{ background: #f6f8fa; padding: 0.15rem 0.35rem; border-radius: 4px; font-size: 0.9em; }}
  table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
  th, td {{ border: 1px solid #d0d7de; padding: 0.45rem 0.65rem; text-align: left; }}
  th {{ background: #f6f8fa; }}
  .badge {{ display: inline-block; padding: 0.15rem 0.5rem; border-radius: 999px; background: #ddf4ff; color: #0969da; font-weight: 600; font-size: 0.85rem; }}
  .kv {{ display: grid; grid-template-columns: 220px 1fr; gap: 0.35rem 1rem; margin: 1rem 0; }}
</style>
</head>
<body>
<h1>cft-lmbench — RO-Crate {e(RO_CRATE_VERSION)} Research Object <span class="badge">{e(crate_profile)} profile</span></h1>
<p>Four-tier semantic-shift benchmark measuring formal-system acquisition vs. pretraining priors against the pinned mechanical <code>cft-fp256</code> authority.</p>

<h2>Cryptographic Identity</h2>
<div class="kv">
  <div><strong>Crate Version</strong></div><div><code>{e(crate_version)}</code> ({e(date_published)})</div>
  <div><strong>Author</strong></div><div>{e(author.name)} ({e(author.orcid or "")})</div>
  <div><strong>Repository</strong></div><div><a href="{e(DEFAULT_REPO_URL)}">{e(DEFAULT_REPO_URL)}</a></div>
  <div><strong>cft-lmbench commit</strong></div><div><code>{e(str(payload_manifest.get("cft_lmbench_commit", "")))}</code></div>
  <div><strong>cft-fp256 commit</strong></div><div><code>{e(str(payload_manifest.get("cft_fp256_commit", "")))}</code></div>
  <div><strong>benchmark manifest SHA-256</strong></div><div><code>{e(str(payload_manifest.get("benchmark_manifest_sha256", "")))}</code></div>
  <div><strong>payload_manifest_sha256</strong></div><div><code>{e(str(payload_manifest.get("payload_manifest_sha256", "")))}</code></div>
  <div><strong>core_experiment_sha256</strong></div><div><code>{e(str(payload_manifest.get("core_experiment_sha256", "")))}</code></div>
  <div><strong>Payload Size</strong></div><div>{payload_manifest.get("file_count", 0)} files ({e(_fmt_bytes(int(payload_manifest.get("total_bytes", 0))))})</div>
</div>

<h2>Archived Baseline Results</h2>
{results_table}

<h2>Registered Independent Audits ({len(registered_audits)})</h2>
{audits_html}

<h2>Offline Verification</h2>
<p>Run <code>bash validate.sh</code> from the unpacked crate root (or see <a href="REPRODUCE.md">REPRODUCE.md</a>).</p>
</body>
</html>
"""
