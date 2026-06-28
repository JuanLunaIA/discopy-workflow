"""Task operation registry.

Each ``op`` name in a workflow maps to a Python callable. The registry is a
thin dict wrapper that:

* validates callables at registration time,
* exposes a frozen ``__getitem__`` for use by both backends,
* ships a :data:`default_registry` with the simple arithmetic operations used
  by the benchmark and the CLI demo.

The default ops are intentionally lightweight (pure functions over integers)
so that the memory benchmark measures *infrastructure* overhead (dict lookups,
per-node allocations, JSON walking) rather than business-logic allocations.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

Op = Callable[..., Any]


class OpRegistry:
    """A registry mapping op names to Python callables."""

    def __init__(self) -> None:
        self._ops: dict[str, Op] = {}

    def register(self, name: str, op: Op) -> Op:
        if not callable(op):
            raise TypeError(f"op for {name!r} must be callable, got {type(op)!r}")
        if not name:
            raise ValueError("op name must be non-empty")
        self._ops[name] = op
        return op

    def get(self, name: str) -> Op:
        try:
            return self._ops[name]
        except KeyError as exc:
            raise KeyError(f"unknown op {name!r}; registered: {sorted(self._ops)}") from exc

    def __contains__(self, name: object) -> bool:
        return name in self._ops

    def __getitem__(self, name: str) -> Op:
        return self.get(name)

    def __len__(self) -> int:
        return len(self._ops)

    def names(self) -> list[str]:
        return sorted(self._ops)


def _make_default_registry() -> OpRegistry:
    """Build the default op registry used by tests and the CLI demo."""
    reg = OpRegistry()

    # Source op: produces the seed value (the first wire).
    def source(*_inputs: int) -> int:
        return 0

    # Generic step: takes one input, returns input + 1.
    # Used by linear_workflow and as the diamond branch op.
    def step(x: int, *_rest: int) -> int:
        return x + 1

    # Merge: sums two inputs into one. Used by the diamond workflow.
    def merge(a: int, b: int) -> int:
        return a + b

    # Variants used by the parameterised benchmark and the ETL demo.
    def double(x: int) -> int:
        return x * 2

    def increment(x: int) -> int:
        return x + 1

    def square(x: int) -> int:
        return x * x

    # Multi-input reduce op used by the ETL diamond's `model` task.
    def combine(a: int, b: int, *_rest: int) -> int:
        return a + b

    reg.register("source", source)
    reg.register("step", step)
    reg.register("merge", merge)
    reg.register("combine", combine)
    reg.register("load", source)
    reg.register("clean", increment)
    reg.register("feat", double)
    reg.register("model", combine)
    reg.register("score", increment)
    reg.register("report", increment)
    reg.register("split_a", double)
    reg.register("split_b", square)
    return reg


default_registry: OpRegistry = _make_default_registry()
