"""Unified evaluation runner, offline scorer, and paired statistical analyzer."""

from .stats import exact_mcnemar_p, summarize_records, wilson_ci

__all__ = ["exact_mcnemar_p", "summarize_records", "wilson_ci"]
