"""Tests for the tracemalloc benchmark harness."""

from __future__ import annotations

import pytest

from discopy_workflow.benchmark import (
    TARGET_REDUCTION_PCT,
    BenchmarkResult,
    compare_backends,
    run_benchmark,
)
from discopy_workflow.schema import linear_workflow
from discopy_workflow.tasks import default_registry


def test_benchmark_result_format_summary() -> None:
    r = BenchmarkResult(
        workflow_size=10,
        iterations=5,
        naive_peak_bytes=1000,
        compiled_peak_bytes=500,
        compile_bytes=200,
        reduction_pct=50.0,
        meets_target=True,
    )
    s = r.format_summary()
    assert "50.00%" in s
    assert "PASS" in s
    d = r.as_dict()
    assert d["workflow_size"] == 10
    assert d["reduction_pct"] == 50.0
    assert d["meets_target"] is True


def test_compare_backends_basic() -> None:
    wf = linear_workflow(8)
    result = compare_backends(wf, default_registry, iterations=20, seed=0)
    assert isinstance(result, BenchmarkResult)
    assert result.workflow_size == 8
    assert result.iterations == 20
    # Both peaks should be non-negative integers.
    assert result.naive_peak_bytes >= 0
    assert result.compiled_peak_bytes >= 0
    # Reduction should be a sane percentage.
    assert -100.0 <= result.reduction_pct <= 100.0


def test_compare_backends_rejects_zero_iterations() -> None:
    wf = linear_workflow(4)
    with pytest.raises(ValueError):
        compare_backends(wf, default_registry, iterations=0)


@pytest.mark.benchmark
def test_benchmark_meets_target_small() -> None:
    """The headline claim: compiled >= 15% memory reduction on a small workflow."""
    wf = linear_workflow(16)
    result = compare_backends(wf, default_registry, iterations=100, seed=0)
    assert result.meets_target, (
        f"expected >= {TARGET_REDUCTION_PCT}% reduction, got {result.reduction_pct:.2f}%\n"
        f"{result.format_summary()}"
    )


@pytest.mark.benchmark
def test_benchmark_meets_target_medium() -> None:
    wf = linear_workflow(64)
    result = compare_backends(wf, default_registry, iterations=100, seed=0)
    assert result.meets_target, (
        f"expected >= {TARGET_REDUCTION_PCT}% reduction, got {result.reduction_pct:.2f}%\n"
        f"{result.format_summary()}"
    )


@pytest.mark.benchmark
def test_benchmark_sweep_meets_target() -> None:
    results = run_benchmark([8, 16, 32], iterations=50)
    assert len(results) == 3
    for r in results:
        assert r.meets_target, f"size {r.workflow_size} failed: {r.format_summary()}"


def test_benchmark_reproducible_within_tolerance() -> None:
    """Two runs of the same benchmark should produce comparable reductions."""
    wf = linear_workflow(16)
    r1 = compare_backends(wf, default_registry, iterations=50, seed=0)
    r2 = compare_backends(wf, default_registry, iterations=50, seed=0)
    # Allow generous tolerance: tracemalloc is sensitive to GC timing.
    assert abs(r1.reduction_pct - r2.reduction_pct) < 30.0
