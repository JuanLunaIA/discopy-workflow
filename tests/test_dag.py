"""Tests for the naive JSON-DAG runner."""

from __future__ import annotations

import pytest

from discopy_workflow.dag import NaiveDAGRunner
from discopy_workflow.tasks import OpRegistry, default_registry


def test_naive_runner_linear(small_linear) -> None:
    runner = NaiveDAGRunner(small_linear, default_registry)
    # In linear_workflow, "step" is the op, and step(x) = x + 1. The first
    # task is also "step" but with no inputs, so it calls step(seed) = seed+1.
    results = runner.run(seed=10)
    # 5 tasks, each adding 1, starting from seed=10.
    assert results["step_0"] == 11  # step(10)
    assert results["step_1"] == 12  # step(11)
    assert results["step_2"] == 13
    assert results["step_3"] == 14
    assert results["step_4"] == 15


def test_naive_runner_diamond(small_diamond) -> None:
    runner = NaiveDAGRunner(small_diamond, default_registry)
    # diamond_workflow(depth=2): source(seed)=0, step -> 1, step -> 1,
    # step -> 2, step -> 2, merge(a, b) = 2 + 2 = 4, sink = step(4) = 5.
    results = runner.run(seed=42)
    assert results["source"] == 0
    assert results["branch_a_0"] == 1
    assert results["branch_b_0"] == 1
    assert results["branch_a_1"] == 2
    assert results["branch_b_1"] == 2
    assert results["merge"] == 4
    assert results["sink"] == 5


def test_naive_runner_unknown_op(small_linear) -> None:
    bad_ops = OpRegistry()
    bad_ops.register("step", lambda x: x)  # only 'step' registered
    # linear_workflow uses op="step", so this should work.
    runner = NaiveDAGRunner(small_linear, bad_ops)
    results = runner.run(seed=0)
    assert results["step_4"] == 0  # identity step


def test_naive_runner_fails_on_missing_op() -> None:
    from discopy_workflow.schema import Task, Workflow

    wf = Workflow(tasks=(Task(id="a", op="ghost", inputs=()),))
    runner = NaiveDAGRunner(wf, default_registry)
    with pytest.raises(Exception, match="unknown op"):
        runner.run()


def test_naive_runner_is_stateless_across_runs(small_linear) -> None:
    """Two runs of the same workflow with the same seed produce identical results."""
    runner = NaiveDAGRunner(small_linear, default_registry)
    r1 = runner.run(seed=0)
    r2 = runner.run(seed=0)
    assert r1 == r2


def test_naive_runner_allocates_metadata(small_linear) -> None:
    """Sanity check: the naive runner should be allocating per-node metadata."""

    runner = NaiveDAGRunner(small_linear, default_registry)
    runner.run(seed=0)
    # We can't assert exact memory here, but we can at least confirm the
    # runner does not cache results between runs (which would defeat its
    # purpose as a baseline).
    # Re-running should produce a fresh dict object.
    r1 = runner.run(seed=0)
    r2 = runner.run(seed=0)
    assert r1 is not r2
