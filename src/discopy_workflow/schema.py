"""Workflow JSON schema + constructors.

A workflow is a JSON-serialisable DAG of tasks. Each task has:

* ``id``    -- a unique string identifier
* ``op``    -- the operation name (must exist in the :class:`OpRegistry`)
* ``inputs``-- a list of upstream task ids whose outputs feed into this task

The package ships two reference workflows used by the test-suite and the CLI
demo:

* :func:`linear_workflow` -- a chain of N tasks, each consuming the previous
  output. The classic "ETL" shape.
* :func:`diamond_workflow` -- a diamond: ``source -> [branch_a, branch_b] ->
  merge``. The smallest non-trivial branching DAG.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class WorkflowError(ValueError):
    """Raised when a workflow document is malformed or cyclic."""


@dataclass(frozen=True)
class Task:
    """A single task in a workflow."""

    id: str
    op: str
    inputs: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "op": self.op, "inputs": list(self.inputs)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Task:
        if "id" not in data or "op" not in data:
            raise WorkflowError(f"task missing 'id' or 'op': {data!r}")
        inputs = tuple(data.get("inputs", []))
        return cls(id=str(data["id"]), op=str(data["op"]), inputs=inputs)


@dataclass(frozen=True)
class Workflow:
    """A workflow is a collection of tasks forming a DAG."""

    tasks: tuple[Task, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"tasks": [t.to_dict() for t in self.tasks]}

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @property
    def task_ids(self) -> list[str]:
        return [t.id for t in self.tasks]

    @property
    def task_map(self) -> dict[str, Task]:
        return {t.id: t for t in self.tasks}


def _validate_dag(tasks: Iterable[Task]) -> None:
    """Validate that the task list forms a well-formed DAG.

    Checks for: duplicate ids, unknown inputs, self-loops, and cycles.
    Raises :class:`WorkflowError` on any violation.
    """
    ids: set[str] = set()
    for t in tasks:
        if t.id in ids:
            raise WorkflowError(f"duplicate task id: {t.id!r}")
        if t.id in t.inputs:
            raise WorkflowError(f"task {t.id!r} depends on itself")
        ids.add(t.id)

    for t in tasks:
        for inp in t.inputs:
            if inp not in ids:
                raise WorkflowError(f"task {t.id!r} references unknown input {inp!r}")

    # Kahn's algorithm for cycle detection. We mutate a copy of indegrees
    # and progressively remove tasks whose inputs are all already emitted.
    pending = list(tasks)
    progressed = True
    while pending and progressed:
        progressed = False
        next_pending: list[Task] = []
        for t in pending:
            if all(inp not in {p.id for p in pending} for inp in t.inputs):
                progressed = True
            else:
                next_pending.append(t)
        pending = next_pending
    if pending:
        cycle_ids = ", ".join(t.id for t in pending)
        raise WorkflowError(f"cycle detected involving: {cycle_ids}")


def load_workflow(data: dict[str, Any] | str | Path) -> Workflow:
    """Load a workflow from a dict, a JSON string, or a path to a JSON file."""
    if isinstance(data, Path):
        text = data.read_text(encoding="utf-8")
        return load_workflow(json.loads(text))
    if isinstance(data, str):
        # Heuristic: treat as a path if it points to an existing file.
        candidate = Path(data)
        if candidate.exists():
            return load_workflow(candidate)
        return load_workflow(json.loads(data))
    if not isinstance(data, dict):
        raise WorkflowError(f"unsupported workflow input: {type(data)!r}")
    if "tasks" not in data:
        raise WorkflowError("workflow document missing 'tasks' key")
    raw_tasks = data["tasks"]
    if not isinstance(raw_tasks, list) or not raw_tasks:
        raise WorkflowError("'tasks' must be a non-empty list")
    tasks = tuple(Task.from_dict(t) for t in raw_tasks)
    _validate_dag(tasks)
    return Workflow(tasks=tasks)


def linear_workflow(n: int, *, op_prefix: str = "step") -> Workflow:
    """Build a linear workflow of ``n`` tasks: ``step_0 >> step_1 >> ... >> step_{n-1}``.

    Each task consumes the previous one's output. The first task is a source.
    Used by the benchmark to stress-test the per-node overhead of the naive
    parser vs. the compiled closure.
    """
    if n < 1:
        raise WorkflowError("linear_workflow requires n >= 1")
    tasks: list[Task] = [Task(id=f"{op_prefix}_0", op=op_prefix, inputs=())]
    for i in range(1, n):
        tasks.append(Task(id=f"{op_prefix}_{i}", op=op_prefix, inputs=(f"{op_prefix}_{i - 1}",)))
    return Workflow(tasks=tuple(tasks))


def diamond_workflow(*, depth: int = 1) -> Workflow:
    """Build a diamond workflow: ``source >> [branch_a, branch_b] >> merge >> sink``.

    With ``depth > 1`` the branches are extended linearly before merging, so the
    diamond can be made arbitrarily wide/deep while remaining a non-trivial DAG.
    """
    if depth < 1:
        raise WorkflowError("diamond_workflow requires depth >= 1")
    tasks: list[Task] = [Task(id="source", op="source", inputs=())]
    branch_a = ["source"]
    branch_b = ["source"]
    for i in range(depth):
        a_id = f"branch_a_{i}"
        b_id = f"branch_b_{i}"
        tasks.append(Task(id=a_id, op="step", inputs=(branch_a[-1],)))
        tasks.append(Task(id=b_id, op="step", inputs=(branch_b[-1],)))
        branch_a.append(a_id)
        branch_b.append(b_id)
    tasks.append(Task(id="merge", op="merge", inputs=(branch_a[-1], branch_b[-1])))
    tasks.append(Task(id="sink", op="step", inputs=("merge",)))
    return Workflow(tasks=tuple(tasks))
