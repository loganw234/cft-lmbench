# Submitted Adversarial Audit Reports

Place validated single-file audit reports here named `<audit_id>.audit.md` (following
`../AUDIT_TEMPLATE.md` and `../audit_report.schema.json`), then seal them into the
RO-Crate via:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=source/cft-lmbench python3 -B -m cft_lmbench.rocrate \
  register-audits . --zip
```
