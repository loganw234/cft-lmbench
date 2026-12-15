"""Frozen 60-task × 4-tier (240 paired instances) semantic-shift benchmark suite."""

from .suite import BenchmarkTask, SUITE_VERSION, build_benchmark_v1

__all__ = ["BenchmarkTask", "SUITE_VERSION", "build_benchmark_v1"]
