"""Naive JSON-DAG parser (the baseline we beat).

This is the kind of DAG runner you find in many data-pipeline libraries:

* It re-walks the workflow description on every call (no compile step).
* It allocates a fresh ``dict`` per task to hold metadata (id, op, inputs,
  status, timing, result handle).
* It resolves upstream results via ``dict[task_id]`` lookups, which on every
  access hash the task id and probe the dict's bucket array.

None of these costs are individually large, but they compound: a workflow of
``M`` tasks run ``N`` times performs ``N * M`` dict allocations, ``N * M``
metadata dicts, and roughly ``N * sum(inputs)`` dict lookups. That is exactly
the per-node overhead the categorical compiler eliminates.

The implementation is deliberately *straightforward* -- it is meant to be a
fair, idiomatic baseline, not a strawman. A more "tuned" baseline (e.g. one
that caches the parsed graph) would defeat the purpose of the comparison.
"""

from __future__ import annotations

import sys
import time
from typing import Any

from .schema import Task, Workflow, WorkflowError
from .tasks import OpRegistry


class NaiveDAGRunner:
    """Run a workflow by walking the JSON-DAG on every invocation."""

    def __init__(self, workflow: Workflow, ops: OpRegistry) -> None:
        self._workflow = workflow
        self._ops = ops
        # NOTE: we deliberately do NOT pre-compile anything here. A naive
        # runner ingests the workflow description on every call.

    @property
    def workflow(self) -> Workflow:
        return self._workflow

    def run(self, seed: Any = None) -> dict[str, Any]:
        """Execute the workflow once.

        Returns a ``{task_id: result}`` dict. Allocates a per-node metadata
        dict for every task on every call.
        """
        # Re-ingest the workflow document on every run. This is the
        # "naive JSON-DAG parser" cost we want to highlight.
        task_map: dict[str, Task] = {
            t.id: Task(id=t.id, op=t.op, inputs=tuple(t.inputs)) for t in self._workflow.tasks
        }
        # Validate op presence up front (mirrors what real parsers do).
        for t in task_map.values():
            if t.op not in self._ops:
                raise WorkflowError(f"unknown op {t.op!r} for task {t.id!r}")

        results: dict[str, Any] = {}
        # Track per-node metadata in a parallel dict, mirroring the bookkeeping
        # that real DAG runners (Airflow, Prefect, etc.) keep per execution.
        node_meta: dict[str, dict[str, Any]] = {}
        for tid, task in task_map.items():
            meta: dict[str, Any] = {
                "id": tid,
                "op": task.op,
                "inputs": list(task.inputs),
                "status": "running",
                "started_at": time.perf_counter(),
            }
            node_meta[tid] = meta
            args = tuple(results[i] for i in task.inputs)
            meta["input_count"] = len(args)
            op = self._ops[task.op]
            results[tid] = op(*args) if args else op(seed)
            meta["status"] = "done"
            meta["finished_at"] = time.perf_counter()
            meta["result_repr"] = repr(results[tid])
            try:
                meta["result_size"] = sys.getsizeof(results[tid])
            except TypeError:
                meta["result_size"] = -1
        return results
