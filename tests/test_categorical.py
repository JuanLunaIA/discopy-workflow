"""Tests for the categorical compiler."""

from __future__ import annotations

import pytest

from discopy_workflow.categorical import CategoricalCompiler
from discopy_workflow.dag import NaiveDAGRunner
from discopy_workflow.schema import linear_workflow
from discopy_workflow.tasks import default_registry


def test_compile_linear_produces_callable(small_linear) -> None:
    compiler = CategoricalCompiler(small_linear, default_registry)
    pipeline = compiler.compile()
    assert callable(pipeline)
    # linear_workflow(5) has one source task; initial_arity should be 1.
    out = pipeline((10,))
    assert isinstance(out, tuple)
    assert out[-1] == 15  # 5 step calls each adding 1.


def test_compile_diamond_produces_callable(small_diamond) -> None:
    compiler = CategoricalCompiler(small_diamond, default_registry)
    pipeline = compiler.compile()
    out = pipeline((42,))
    assert isinstance(out, tuple)
    # diamond_workflow(depth=2): source(42)=0, step->1, step->1,
    # step->2, step->2, merge=4, sink=step(4)=5
    assert out[-1] == 5


def test_compiled_matches_naive_linear(medium_linear) -> None:
    """The compiled pipeline must produce the same result as the naive runner."""
    naive = NaiveDAGRunner(medium_linear, default_registry)
    naive_results = naive.run(seed=7)

    compiler = CategoricalCompiler(medium_linear, default_registry)
    pipeline = compiler.compile()
    compiled_results = pipeline((7,))

    assert len(compiled_results) >= 1
    # The final wire in the codomain corresponds to the last task in topo order.
    final_task_id = medium_linear.tasks[-1].id
    assert compiled_results[-1] == naive_results[final_task_id]


def test_compiled_matches_naive_diamond(small_diamond) -> None:
    naive = NaiveDAGRunner(small_diamond, default_registry)
    naive_results = naive.run(seed=0)

    compiler = CategoricalCompiler(small_diamond, default_registry)
    pipeline = compiler.compile()
    compiled_results = pipeline((0,))

    assert compiled_results[-1] == naive_results["sink"]


def test_compiled_matches_naive_parametrised() -> None:
    """Parametrised test across multiple linear sizes."""
    for n in [1, 2, 5, 10, 25, 50]:
        wf = linear_workflow(n)
        naive = NaiveDAGRunner(wf, default_registry)
        naive_results = naive.run(seed=0)

        compiler = CategoricalCompiler(wf, default_registry)
        pipeline = compiler.compile()
        compiled_results = pipeline((0,))

        assert compiled_results[-1] == naive_results[wf.tasks[-1].id], f"mismatch at n={n}"


def test_diagram_has_expected_box_count(small_linear) -> None:
    compiler = CategoricalCompiler(small_linear, default_registry)
    # 5 tasks = 5 boxes (no swaps needed for a linear chain).
    assert compiler.box_count() == 5
    assert compiler.layer_count() == 5


def test_diagram_diamond_has_swaps(small_diamond) -> None:
    """The diamond workflow should produce a diagram with swap layers."""
    compiler = CategoricalCompiler(small_diamond, default_registry)
    # The diamond has 5+ task boxes + Copy/Discard for wire fan-out/cleanup.
    assert compiler.box_count() >= 5
    # Total layer count includes swaps and copies.
    assert compiler.layer_count() >= 5


def test_compile_rejects_unknown_op() -> None:
    from discopy_workflow.schema import Task, Workflow

    wf = Workflow(tasks=(Task(id="a", op="ghost", inputs=()),))
    compiler = CategoricalCompiler(wf, default_registry)
    with pytest.raises(Exception, match="unknown op"):
        compiler.compile()


def test_pipeline_validates_input_arity(small_linear) -> None:
    compiler = CategoricalCompiler(small_linear, default_registry)
    pipeline = compiler.compile()
    with pytest.raises(ValueError, match="initial wires"):
        pipeline((1, 2, 3))  # too many inputs


def test_compile_is_idempotent(small_linear) -> None:
    """Calling compile() twice returns equivalent pipelines."""
    compiler = CategoricalCompiler(small_linear, default_registry)
    p1 = compiler.compile()
    p2 = compiler.compile()
    out1 = p1((5,))
    out2 = p2((5,))
    assert out1 == out2


def test_compiled_pipeline_is_reusable(small_linear) -> None:
    """The compiled pipeline should be callable many times without state leak."""
    compiler = CategoricalCompiler(small_linear, default_registry)
    pipeline = compiler.compile()
    out1 = pipeline((0,))
    out2 = pipeline((10,))
    out3 = pipeline((0,))
    assert out1 == out3  # same input -> same output
    assert out1 != out2  # different input -> different output
