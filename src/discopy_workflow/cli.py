"""Command-line interface for discopy-workflow.

Usage examples
--------------

Run the default benchmark sweep::

    $ discopy-workflow benchmark

Benchmark a specific workflow JSON file::

    $ discopy-workflow benchmark --workflow path/to/workflow.json --iterations 200

Print the DisCoPy diagram for a workflow (without running it)::

    $ discopy-workflow diagram --workflow path/to/workflow.json

Run a single execution and print the result::

    $ discopy-workflow run --workflow path/to/workflow.json --seed 42
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .benchmark import compare_backends, run_benchmark
from .categorical import CategoricalCompiler
from .dag import NaiveDAGRunner
from .schema import Workflow, diamond_workflow, linear_workflow, load_workflow
from .tasks import default_registry


def _resolve_workflow(args: argparse.Namespace) -> Workflow:
    """Resolve the --workflow / --preset / --size arguments into a Workflow."""
    if args.workflow:
        path = Path(args.workflow)
        return load_workflow(path if path.exists() else args.workflow)
    if args.preset == "linear":
        return linear_workflow(args.size)
    if args.preset == "diamond":
        return diamond_workflow(depth=args.depth)
    raise SystemExit("error: must specify --workflow PATH or --preset {linear,diamond}")


def _cmd_benchmark(args: argparse.Namespace) -> int:
    ops = default_registry
    if args.workflow or args.preset:
        wf = _resolve_workflow(args)
        result = compare_backends(wf, ops, iterations=args.iterations, seed=args.seed)
        print(result.format_summary())
        print()
        print(json.dumps(result.as_dict(), indent=2))
        return 0 if result.meets_target else 1

    # Default: sweep across sizes.
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else None
    results = run_benchmark(sizes, iterations=args.iterations, seed=args.seed, ops=ops)
    print("DisCoPy Workflow -- memory benchmark sweep")
    print("=" * 60)
    for r in results:
        print(r.format_summary())
        print()
    all_pass = all(r.meets_target for r in results)
    print("=" * 60)
    print(f"All sizes meet >= 15% target: {'YES' if all_pass else 'NO'}")
    return 0 if all_pass else 1


def _cmd_diagram(args: argparse.Namespace) -> int:
    wf = _resolve_workflow(args)
    compiler = CategoricalCompiler(wf, default_registry)
    diag = compiler.diagram
    print(f"Workflow: {len(wf.tasks)} tasks")
    print(f"Diagram:  {len(diag.boxes)} boxes, {len(diag.inside)} layers")
    print(f"Dom: {diag.dom}")
    print(f"Cod: {diag.cod}")
    print()
    print("Boxes (in execution order):")
    for i, layer in enumerate(diag.inside):
        box = layer.boxes[0]
        offset = diag.offsets[i]
        print(f"  [{i:3d}] offset={offset}  box={box}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    wf = _resolve_workflow(args)
    ops = default_registry

    print("# Naive run")
    naive = NaiveDAGRunner(wf, ops)
    naive_results = naive.run(seed=args.seed)
    print(json.dumps({k: repr(v) for k, v in naive_results.items()}, indent=2))

    print()
    print("# Compiled run")
    compiler = CategoricalCompiler(wf, ops)
    pipeline = compiler.compile()
    source_ids = [t.id for t in wf.tasks if not t.inputs]
    initial = tuple(args.seed for _ in source_ids)
    wires = pipeline(initial)
    print(f"initial wires: {initial}")
    print(f"final wires:   {wires}")

    # Verify both backends produce equivalent final results.
    final_naive = naive_results[wf.tasks[-1].id]
    # The last wire in the codomain corresponds to the last task in topo order.
    # For linear workflows that's the last task in the document.
    final_compiled = wires[-1]
    if final_naive != final_compiled:
        print(
            f"\nWARNING: results diverge! naive={final_naive!r} compiled={final_compiled!r}",
            file=sys.stderr,
        )
        return 2
    print(f"\nBoth backends agree: final result = {final_naive!r}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="discopy-workflow",
        description="Compositional workflow pipelines via DisCoPy.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # Common workflow-selection flags, shared across subcommands.
    def add_workflow_args(p: argparse.ArgumentParser) -> None:
        g = p.add_mutually_exclusive_group()
        g.add_argument("--workflow", help="path to a workflow JSON file")
        g.add_argument(
            "--preset",
            choices=["linear", "diamond"],
            help="use a built-in workflow preset",
        )
        p.add_argument(
            "--size", type=int, default=16, help="size for --preset linear (default: 16)"
        )
        p.add_argument(
            "--depth", type=int, default=1, help="depth for --preset diamond (default: 1)"
        )
        p.add_argument("--seed", type=int, default=0, help="seed value for source tasks")

    p_bench = sub.add_parser("benchmark", help="run the tracemalloc benchmark")
    add_workflow_args(p_bench)
    p_bench.add_argument("--iterations", type=int, default=100, help="executions per traced region")
    p_bench.add_argument(
        "--sizes",
        help="comma-separated workflow sizes for the default sweep (e.g. 8,16,32,64)",
    )
    p_bench.set_defaults(func=_cmd_benchmark)

    p_diag = sub.add_parser("diagram", help="print the DisCoPy diagram for a workflow")
    add_workflow_args(p_diag)
    p_diag.set_defaults(func=_cmd_diagram)

    p_run = sub.add_parser("run", help="run a workflow once via each backend and compare")
    add_workflow_args(p_run)
    p_run.set_defaults(func=_cmd_run)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
