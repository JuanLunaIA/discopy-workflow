"""DisCoPy Workflow: compositional workflow pipelines with categorical compilation.

This package implements two execution backends for workflow DAGs:

* :class:`discopy_workflow.dag.NaiveDAGRunner` -- a baseline JSON-DAG parser that
  walks the workflow on every execution, allocating per-node dictionaries and
  routing data through ``dict`` lookups.
* :class:`discopy_workflow.categorical.CategoricalCompiler` -- compiles the same
  workflow into a DisCoPy :class:`discopy.monoidal.Diagram`, then freezes the
  diagram into a single Python closure that threads wires through pre-resolved
  callables. No parsing, no per-node allocations, no ``dict`` lookups at
  execution time.

The :mod:`discopy_workflow.benchmark` module wraps both backends in a
``tracemalloc`` harness and reports the peak-memory delta.
"""

from .benchmark import BenchmarkResult, compare_backends, run_benchmark
from .categorical import CategoricalCompiler, CompiledPipeline
from .dag import NaiveDAGRunner, WorkflowError
from .schema import Task, Workflow, diamond_workflow, linear_workflow, load_workflow
from .tasks import OpRegistry, default_registry

__version__ = "0.1.0"

__all__ = [
    "NaiveDAGRunner",
    "WorkflowError",
    "CategoricalCompiler",
    "CompiledPipeline",
    "BenchmarkResult",
    "compare_backends",
    "run_benchmark",
    "OpRegistry",
    "default_registry",
    "Workflow",
    "Task",
    "load_workflow",
    "linear_workflow",
    "diamond_workflow",
]
