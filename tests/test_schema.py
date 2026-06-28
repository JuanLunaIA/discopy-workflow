"""Tests for the workflow schema and validation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from discopy_workflow.schema import (
    Task,
    WorkflowError,
    diamond_workflow,
    linear_workflow,
    load_workflow,
)


def test_linear_workflow_basic() -> None:
    wf = linear_workflow(3)
    assert len(wf.tasks) == 3
    assert wf.tasks[0].inputs == ()
    assert wf.tasks[1].inputs == ("step_0",)
    assert wf.tasks[2].inputs == ("step_1",)
    assert wf.task_ids == ["step_0", "step_1", "step_2"]


def test_linear_workflow_too_small() -> None:
    with pytest.raises(WorkflowError):
        linear_workflow(0)


def test_diamond_workflow_basic() -> None:
    wf = diamond_workflow(depth=1)
    # source, branch_a_0, branch_b_0, merge, sink = 5 tasks
    assert len(wf.tasks) == 5
    merge = wf.task_map["merge"]
    assert set(merge.inputs) == {"branch_a_0", "branch_b_0"}
    sink = wf.task_map["sink"]
    assert sink.inputs == ("merge",)


def test_diamond_workflow_depth_3() -> None:
    wf = diamond_workflow(depth=3)
    # source + 2*depth branches + merge + sink
    assert len(wf.tasks) == 1 + 2 * 3 + 1 + 1


def test_load_workflow_from_dict() -> None:
    data = {"tasks": [{"id": "a", "op": "load", "inputs": []}]}
    wf = load_workflow(data)
    assert wf.tasks[0].id == "a"


def test_load_workflow_from_json_string() -> None:
    s = '{"tasks": [{"id": "a", "op": "load", "inputs": []}]}'
    wf = load_workflow(s)
    assert wf.tasks[0].id == "a"


def test_load_workflow_from_file(tmp_path: Path) -> None:
    p = tmp_path / "wf.json"
    p.write_text('{"tasks": [{"id": "a", "op": "load", "inputs": []}]}')
    wf = load_workflow(p)
    assert wf.tasks[0].id == "a"
    # Also test the string-as-path branch.
    wf2 = load_workflow(str(p))
    assert wf2.tasks[0].id == "a"


def test_load_workflow_rejects_duplicate_ids() -> None:
    data = {
        "tasks": [
            {"id": "a", "op": "load", "inputs": []},
            {"id": "a", "op": "step", "inputs": ["a"]},
        ]
    }
    with pytest.raises(WorkflowError, match="duplicate"):
        load_workflow(data)


def test_load_workflow_rejects_unknown_input() -> None:
    data = {"tasks": [{"id": "a", "op": "load", "inputs": ["ghost"]}]}
    with pytest.raises(WorkflowError, match="unknown input"):
        load_workflow(data)


def test_load_workflow_rejects_self_loop() -> None:
    data = {"tasks": [{"id": "a", "op": "load", "inputs": ["a"]}]}
    with pytest.raises(WorkflowError, match="depends on itself"):
        load_workflow(data)


def test_load_workflow_rejects_cycle() -> None:
    data = {
        "tasks": [
            {"id": "a", "op": "load", "inputs": ["c"]},
            {"id": "b", "op": "step", "inputs": ["a"]},
            {"id": "c", "op": "step", "inputs": ["b"]},
        ]
    }
    with pytest.raises(WorkflowError, match="cycle"):
        load_workflow(data)


def test_workflow_round_trip_json() -> None:
    wf = linear_workflow(4)
    s = wf.to_json()
    wf2 = load_workflow(json.loads(s))
    assert wf2.task_ids == wf.task_ids


def test_task_immutable() -> None:
    t = Task(id="a", op="load", inputs=())
    # Frozen dataclass raises FrozenInstanceError (a subclass of AttributeError)
    # on attribute assignment.
    with pytest.raises(AttributeError):
        t.id = "b"  # type: ignore[misc]
