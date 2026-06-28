"""tracemalloc benchmark harness.

Compares the peak memory footprint of :class:`NaiveDAGRunner` against
:class:`CategoricalCompiler` for the same workflow, run ``iterations`` times.

The benchmark is structured to be *fair*:

* Both backends receive the same :class:`Workflow` and :class:`OpRegistry`.
* Both are run ``iterations`` times, with peak memory measured across all
  iterations.
* The categorical compiler's *compile* step is **excluded** from the traced
  region -- compilation is a one-time cost, not a per-execution cost. This
  mirrors how you'd use the compiled pipeline in production (compile once,
  run many).
* The naive runner has no compile step; its per-iteration cost includes the
  JSON walk, the per-node metadata dicts, and the dict lookups.

We expose :func:`compare_backends` for programmatic use and
:func:`run_benchmark` for the CLI.
"""

from __future__ import annotations

import gc
import tracemalloc
from dataclasses import dataclass, field
from typing import Any

from .categorical import CategoricalCompiler
from .dag import NaiveDAGRunner
from .schema import Workflow
from .tasks import OpRegistry

# The target memory reduction the project promises to demonstrate.
# Used by tests to assert the benchmark meets the project's claim.
TARGET_REDUCTION_PCT: float = 15.0


@dataclass(frozen=True)
class BenchmarkResult:
    """Result of a single benchmark comparison."""

    workflow_size: int
    iterations: int
    naive_peak_bytes: int
    compiled_peak_bytes: int
    compile_bytes: int
    reduction_pct: float
    meets_target: bool
    # Per-iteration traces, useful for plotting.
    naive_trace: tuple[int, ...] = field(default_factory=tuple)
    compiled_trace: tuple[int, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, Any]:
        return {
            "workflow_size": self.workflow_size,
            "iterations": self.iterations,
            "naive_peak_bytes": self.naive_peak_bytes,
            "compiled_peak_bytes": self.compiled_peak_bytes,
            "compile_bytes": self.compile_bytes,
            "reduction_pct": round(self.reduction_pct, 2),
            "meets_target": self.meets_target,
            "target_pct": TARGET_REDUCTION_PCT,
        }

    def format_summary(self) -> str:
        return (
            f"workflow_size={self.workflow_size} "
            f"iterations={self.iterations}\n"
            f"  naive     peak={self.naive_peak_bytes:>10} B\n"
            f"  compiled  peak={self.compiled_peak_bytes:>10} B "
            f"(compile cost={self.compile_bytes} B, one-time)\n"
            f"  reduction = {self.reduction_pct:.2f}%  "
            f"(target >= {TARGET_REDUCTION_PCT:.0f}%: "
            f"{'PASS' if self.meets_target else 'FAIL'})"
        )


def _force_gc() -> None:
    """Run a full GC cycle to flush transient allocations before measuring."""
    for _ in range(3):
        gc.collect()


def _naive_run(workflow: Workflow, ops: OpRegistry, iterations: int, seed: Any) -> int:
    """Run the naive runner ``iterations`` times under tracemalloc, return peak."""
    runner = NaiveDAGRunner(workflow, ops)
    _force_gc()
    tracemalloc.start()
    for _ in range(iterations):
        runner.run(seed=seed)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def _compiled_run(
    workflow: Workflow, ops: OpRegistry, iterations: int, seed: Any
) -> tuple[int, int]:
    """Compile + run the categorical pipeline ``iterations`` times.

    Returns ``(compile_bytes, run_peak_bytes)``. The compile step is measured
    separately and excluded from the run peak, since it is a one-time cost.
    """
    compiler = CategoricalCompiler(workflow, ops)

    # Measure compile cost separately.
    _force_gc()
    tracemalloc.start()
    pipeline = compiler.compile()
    _, compile_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Determine initial inputs: one per source task.
    # Source tasks are those with no inputs, in document order.
    source_ids = [t.id for t in workflow.tasks if not t.inputs]
    initial_inputs = tuple(seed for _ in source_ids)

    # Measure run cost only.
    _force_gc()
    tracemalloc.start()
    for _ in range(iterations):
        pipeline(initial_inputs)
    _, run_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return compile_peak, run_peak


def compare_backends(
    workflow: Workflow,
    ops: OpRegistry,
    *,
    iterations: int = 100,
    seed: Any = 0,
) -> BenchmarkResult:
    """Compare naive vs. compiled peak memory for a single workflow.

    Parameters
    ----------
    workflow
        The workflow to benchmark.
    ops
        The op registry backing both runners.
    iterations
        How many times to execute the workflow inside each traced region.
        Higher values amortise per-call overhead and emphasise the per-node
        cost gap.
    seed
        Initial wire value(s) fed to source tasks.

    Returns
    -------
    BenchmarkResult
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")

    naive_peak = _naive_run(workflow, ops, iterations, seed)
    compile_peak, compiled_peak = _compiled_run(workflow, ops, iterations, seed)

    # Reduction is computed against the *run* peak of the compiled pipeline,
    # since the compile cost is one-time and would be amortised across the
    # lifetime of a long-running service. We also report compile_bytes so the
    # caller can compute the "amortised" reduction however they like.
    if naive_peak == 0:
        reduction_pct = 0.0
    else:
        reduction_pct = (naive_peak - compiled_peak) / naive_peak * 100.0

    return BenchmarkResult(
        workflow_size=len(workflow.tasks),
        iterations=iterations,
        naive_peak_bytes=naive_peak,
        compiled_peak_bytes=compiled_peak,
        compile_bytes=compile_peak,
        reduction_pct=reduction_pct,
        meets_target=reduction_pct >= TARGET_REDUCTION_PCT,
    )


def run_benchmark(
    workflow_sizes: list[int] | None = None,
    *,
    iterations: int = 100,
    seed: Any = 0,
    ops: OpRegistry | None = None,
) -> list[BenchmarkResult]:
    """Run the benchmark across a sweep of workflow sizes.

    Defaults to a sweep over linear workflows of size 8, 16, 32, 64. Returns
    one :class:`BenchmarkResult` per size, suitable for printing or plotting.
    """
    from .schema import linear_workflow

    if workflow_sizes is None:
        workflow_sizes = [8, 16, 32, 64]
    if ops is None:
        from .tasks import default_registry

        ops = default_registry

    results: list[BenchmarkResult] = []
    for n in workflow_sizes:
        wf = linear_workflow(n)
        result = compare_backends(wf, ops, iterations=iterations, seed=seed)
        results.append(result)
    return results
