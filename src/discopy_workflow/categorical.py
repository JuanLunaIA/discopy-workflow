"""Categorical compiler: DisCoPy diagram -> frozen Python closure.

This is the optimisation target. We compile a workflow into a
:class:`discopy.monoidal.Diagram` (the categorical representation), then walk
the diagram's layers and offsets to emit a single Python closure that runs
the whole pipeline.

Why this saves memory
---------------------

The naive runner re-parses the workflow on every call, allocates a metadata
dict per task, and routes data through ``dict[task_id]`` lookups. The
categorical compiler:

1. **Parses once.** The DisCoPy diagram is an immutable tuple-of-layers
   structure built at compile time. Execution reuses it without re-reading
   the workflow.
2. **Replaces dicts with tuples.** Wires are stored in a single ``tuple``
   that is sliced and reassembled per layer -- no per-node dicts, no hashing.
3. **Pre-resolves callables.** The box -> callable mapping is captured in a
   flat ``tuple`` indexed by box position. At runtime, lookup is
   ``callables[i]`` -- O(1) pointer arithmetic, no dict probing.
4. **No metadata bookkeeping.** The compiler drops the per-node status/timing
   dicts the naive runner maintains. If you need them, attach them externally
   -- they should not be baked into the hot path.

The result is that the *execution* memory of the compiled pipeline is
essentially constant in the workflow size, while the naive runner's execution
memory grows linearly with the number of tasks.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import reduce
from typing import Any

from discopy.markov import Box, Copy, Diagram, Discard, Id, Swap, Ty

from .schema import Task, Workflow, WorkflowError
from .tasks import OpRegistry


def _tensor(tys: list[Ty]) -> Ty:
    """Tensor a list of types together, returning ``Ty()`` for the empty list.

    We use this instead of ``Ty(*tys)`` because ``Ty`` is itself a single
    object, so ``Ty(*[Ty('a'), Ty('b')])`` would nest each Ty as an atom
    rather than flattening them into a 2-atom Ty.
    """
    return reduce(lambda a, b: a @ b, tys, Ty())


# A compiled pipeline is just a Python callable. We give it a name so the
# CLI / docs can refer to it concretely.
CompiledPipeline = Callable[[tuple[Any, ...]], tuple[Any, ...]]


def _wire_ty(wire_name: str) -> Ty:
    """The DisCoPy type that labels a wire identified by ``wire_name``.

    Wire names are canonical strings: either ``f"w_{task_id}"`` for an output
    wire produced by task ``task_id``, or ``f"seed_{task_id}"`` for a seed
    wire consumed by a source task. Both are just wrapped in ``Ty`` to give a
    unique type per task output. Multiple copies of the same task's output
    (created via ``Copy``) all share the same type -- this is what lets the
    diagram type-check, since ``Copy(x, n)`` produces ``x @ x @ ... @ x``.
    """
    return Ty(wire_name)


def _out_wire(task_id: str) -> str:
    """The base wire name for ``task_id``'s output. Shared by all copies."""
    return f"w_{task_id}"


def _seed_wire(task_id: str) -> str:
    return f"seed_{task_id}"


def _topological_order(workflow: Workflow) -> list[Task]:
    """Return workflow tasks in a topological order.

    Uses Kahn's algorithm. Ties are broken by the input document's order so
    that the diagram is deterministic across runs.
    """
    task_map = workflow.task_map
    indegree: dict[str, int] = {t.id: len(t.inputs) for t in workflow.tasks}
    # Children adjacency: task -> tasks that consume its output.
    children: dict[str, list[str]] = {t.id: [] for t in workflow.tasks}
    for t in workflow.tasks:
        for inp in t.inputs:
            children[inp].append(t.id)

    order: list[Task] = []
    # Use the original document order for deterministic tie-breaking.
    queue: list[str] = [t.id for t in workflow.tasks if indegree[t.id] == 0]
    while queue:
        # Pop in document order (stable).
        queue.sort(key=lambda tid: [t.id for t in workflow.tasks].index(tid))
        tid = queue.pop(0)
        order.append(task_map[tid])
        for child in children[tid]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
    if len(order) != len(workflow.tasks):
        # Should be unreachable -- schema validation already rejects cycles.
        raise WorkflowError("workflow is not a DAG")
    return order


def _build_diagram(workflow: Workflow, ops: OpRegistry) -> Diagram:
    """Build a Markov-category DisCoPy diagram from a workflow.

    Strategy
    --------
    The workflow DAG is encoded as a string diagram in the Markov category
    (symmetric monoidal + ``Copy`` for wire fan-out + ``Discard`` for unused
    wires). Each task is a box; each task's output wire is fanned out to one
    copy per downstream consumer (via ``Copy``), so every consumer reads its
    own copy.

    We maintain a *wire stack*: a list of wire-name strings describing what
    each currently live wire carries. For each task in topological order:

    * Source task: applies its box on its seed wire, producing an output wire.
    * Regular task: routes its input wires (copies of upstream outputs) to
      adjacent positions via ``Swap``, then applies the box, producing a
      single output wire.

    After each box, we immediately fan out the output wire to one copy per
    consumer (using ``Copy`` when there is more than one consumer, leaving
    the wire alone otherwise). At the end, we ``Discard`` all wires except
    the final sink's.

    This produces a faithful categorical encoding of the workflow DAG, with
    explicit structural sharing (``Copy``) and explicit cleanup (``Discard``)
    that the naive JSON-DAG parser hides inside dict lookups.
    """
    order = _topological_order(workflow)

    # Pre-pass: count consumers per task. Tasks with 0 consumers are sinks;
    # we keep their output as the diagram's codomain.
    consumer_count: dict[str, int] = {t.id: 0 for t in workflow.tasks}
    for t in workflow.tasks:
        for inp in t.inputs:
            consumer_count[inp] += 1
    # The "final" sink is the last task in topological order that has 0
    # consumers. For most workflows there is exactly one such task; we treat
    # *all* zero-consumer tasks as sinks and keep their wires.
    sink_ids = {tid for tid, c in consumer_count.items() if c == 0}

    # For each task, we will produce max(1, consumer_count) copies of its
    # output wire. Each copy is named ``f"w_{task_id}_{copy_idx}"``. When a
    # consumer task lists ``task_id`` in its inputs, it consumes the next
    # available copy (in the order the consumers appear in the document).
    copies_per_task: dict[str, int] = {tid: max(1, consumer_count[tid]) for tid in consumer_count}
    # Track the next-unused copy index per task, for consumer assignment.
    # (Currently unused -- the compiler finds copies by first-match in the
    # wire_stack -- but kept here for future explicit copy-index tracking.)
    # next_copy: dict[str, int] = {tid: 0 for tid in consumer_count}

    # Seed wires: one per source task.
    source_tasks = [t for t in order if not t.inputs]
    seed_wire_names = [_seed_wire(t.id) for t in source_tasks]
    diagram: Diagram = Id(_tensor([_wire_ty(n) for n in seed_wire_names]))
    wire_stack: list[str] = list(seed_wire_names)

    for task in order:
        if task.op not in ops:
            raise WorkflowError(f"unknown op {task.op!r} for task {task.id!r}")

        out_wire_base = _out_wire(task.id)
        out_ty = _wire_ty(out_wire_base)

        if not task.inputs:
            # Source task: consumes its seed wire.
            seed_name = _seed_wire(task.id)
            seed_pos = wire_stack.index(seed_name)
            box = Box(
                f"{task.id}:{task.op}",
                _wire_ty(seed_name),
                out_ty,
            )
            pre = _tensor([_wire_ty(n) for n in wire_stack[:seed_pos]])
            post = _tensor([_wire_ty(n) for n in wire_stack[seed_pos + 1 :]])
            diagram = diagram >> Id(pre) @ box @ Id(post)
            # Replace the seed wire with the task's output wire.
            wire_stack = wire_stack[:seed_pos] + [out_wire_base] + wire_stack[seed_pos + 1 :]
        else:
            # Regular task: route its input wires to adjacent positions via
            # swaps, then apply the box. Each input is a copy of an upstream
            # task's output; since copies share a type, we grab the first
            # matching wire from the stack.
            input_wire_names: list[str] = []
            for inp in task.inputs:
                inp_base = _out_wire(inp)
                pos = next(i for i, n in enumerate(wire_stack) if n == inp_base)
                input_wire_names.append(wire_stack[pos])

            box = Box(
                f"{task.id}:{task.op}",
                _tensor([_wire_ty(n) for n in input_wire_names]),
                out_ty,
            )

            # Bring input wires adjacent at the smallest input position.
            input_positions = [wire_stack.index(n) for n in input_wire_names]
            target_pos = min(input_positions)
            stack = list(wire_stack)
            for slot, input_name in enumerate(input_wire_names):
                current_pos = stack.index(input_name)
                desired_pos = target_pos + slot
                while current_pos > desired_pos:
                    left_name = stack[current_pos - 1]
                    right_name = stack[current_pos]
                    left_ty = _wire_ty(left_name)
                    right_ty = _wire_ty(right_name)
                    pre = _tensor([_wire_ty(n) for n in stack[: current_pos - 1]])
                    post = _tensor([_wire_ty(n) for n in stack[current_pos + 1 :]])
                    diagram = diagram >> Id(pre) @ Swap(left_ty, right_ty) @ Id(post)
                    stack[current_pos - 1], stack[current_pos] = right_name, left_name
                    current_pos -= 1
                while current_pos < desired_pos:
                    left_name = stack[current_pos]
                    right_name = stack[current_pos + 1]
                    left_ty = _wire_ty(left_name)
                    right_ty = _wire_ty(right_name)
                    pre = _tensor([_wire_ty(n) for n in stack[:current_pos]])
                    post = _tensor([_wire_ty(n) for n in stack[current_pos + 2 :]])
                    diagram = diagram >> Id(pre) @ Swap(left_ty, right_ty) @ Id(post)
                    stack[current_pos], stack[current_pos + 1] = right_name, left_name
                    current_pos += 1

            pre = _tensor([_wire_ty(n) for n in stack[:target_pos]])
            post = _tensor([_wire_ty(n) for n in stack[target_pos + len(task.inputs) :]])
            diagram = diagram >> Id(pre) @ box @ Id(post)
            stack = stack[:target_pos] + [out_wire_base] + stack[target_pos + len(task.inputs) :]
            wire_stack = stack

        # Fan out the output wire into the required number of copies.
        n_copies = copies_per_task[task.id]
        if n_copies > 1:
            primary_pos = wire_stack.index(out_wire_base)
            pre = _tensor([_wire_ty(n) for n in wire_stack[:primary_pos]])
            post = _tensor([_wire_ty(n) for n in wire_stack[primary_pos + 1 :]])
            # Copy(x, n) takes x and produces x @ x @ ... @ x (n copies),
            # all sharing the same type. We track the copies in the wire_stack
            # by repeating the base name n times.
            diagram = diagram >> Id(pre) @ Copy(out_ty, n_copies) @ Id(post)
            wire_stack = (
                wire_stack[:primary_pos]
                + [out_wire_base] * n_copies
                + wire_stack[primary_pos + 1 :]
            )

    # Discard all wires that are not a sink's output. The remaining wires
    # form the diagram's codomain.
    sink_wire_bases = {_out_wire(tid) for tid in sink_ids}
    discard_indices = [i for i, n in enumerate(wire_stack) if n not in sink_wire_bases]
    # Discard right-to-left to keep positions stable as we remove them.
    for i in reversed(discard_indices):
        n = wire_stack[i]
        pre = _tensor([_wire_ty(m) for m in wire_stack[:i]])
        post = _tensor([_wire_ty(m) for m in wire_stack[i + 1 :]])
        diagram = diagram >> Id(pre) @ Discard(_wire_ty(n)) @ Id(post)
        wire_stack = wire_stack[:i] + wire_stack[i + 1 :]

    return diagram


class CategoricalCompiler:
    """Compile a workflow into a frozen Python closure via DisCoPy."""

    def __init__(self, workflow: Workflow, ops: OpRegistry) -> None:
        self._workflow = workflow
        self._ops = ops
        self._diagram: Diagram | None = None
        self._plan: _ExecutionPlan | None = None

    @property
    def workflow(self) -> Workflow:
        return self._workflow

    @property
    def diagram(self) -> Diagram:
        """Lazily build and cache the DisCoPy diagram for this workflow."""
        if self._diagram is None:
            self._diagram = _build_diagram(self._workflow, self._ops)
        return self._diagram

    def compile(self) -> CompiledPipeline:
        """Compile the workflow into a Python callable.

        The callable takes a tuple of initial wire values (one per source
        task, in document order) and returns a tuple of final wire values
        (one per wire in the diagram's codomain, left-to-right).
        """
        diag = self.diagram
        self._plan = _ExecutionPlan.from_diagram(diag, self._ops)
        return self._plan.run

    def box_count(self) -> int:
        """Number of boxes (non-identity morphisms) in the diagram."""
        return len(self.diagram.boxes)

    def layer_count(self) -> int:
        """Number of layers in the diagram (one per box)."""
        return len(self.diagram.inside)


class _ExecutionPlan:
    """A frozen execution plan extracted from a DisCoPy diagram.

    The plan is a flat collection of parallel tuples -- one entry per layer --
    plus the initial wire arity. The :meth:`run` closure threads a tuple of
    wire values through these layers. No dict lookups, no per-node allocations
    -- just tuple slicing, identity tests, and function calls.

    Layer kinds
    -----------
    Each layer is one of:

    * ``KIND_BOX``     -- a regular task box. Calls ``op(*args)`` and replaces
                          ``dom_n`` wires with ``cod_n`` output wires.
    * ``KIND_SWAP``    -- exchanges two adjacent wires at ``offset``.
    * ``KIND_COPY``    -- duplicates the wire at ``offset`` into ``cod_n``
                          copies (``dom_n`` is always 1).
    * ``KIND_DISCARD`` -- removes the wire at ``offset`` (``cod_n`` = 0).
    """

    KIND_BOX = 0
    KIND_SWAP = 1
    KIND_COPY = 2
    KIND_DISCARD = 3

    __slots__ = (
        "initial_arity",
        "kinds",
        "callables",
        "dom_arities",
        "cod_arities",
        "offsets",
    )

    def __init__(
        self,
        initial_arity: int,
        kinds: tuple[int, ...],
        callables: tuple[Callable[..., Any] | None, ...],
        dom_arities: tuple[int, ...],
        cod_arities: tuple[int, ...],
        offsets: tuple[int, ...],
    ) -> None:
        self.initial_arity = initial_arity
        self.kinds = kinds
        self.callables = callables
        self.dom_arities = dom_arities
        self.cod_arities = cod_arities
        self.offsets = offsets

    @classmethod
    def from_diagram(cls, diagram: Diagram, ops: OpRegistry) -> _ExecutionPlan:
        """Build an execution plan by walking the diagram's layers.

        Each layer contributes one entry. We classify by Python type
        (``Swap``, ``Copy``, or regular ``Box``) at compile time so the run
        loop can dispatch on an integer kind without re-inspecting the
        diagram.
        """
        initial_arity = len(diagram.dom)
        kinds: list[int] = []
        callables: list[Callable[..., Any] | None] = []
        dom_arities: list[int] = []
        cod_arities: list[int] = []
        offsets: list[int] = []

        for layer, offset in zip(diagram.inside, diagram.offsets, strict=True):
            box = layer.boxes[0]
            if isinstance(box, Swap):
                kinds.append(cls.KIND_SWAP)
                callables.append(None)
                dom_arities.append(2)
                cod_arities.append(2)
                offsets.append(offset)
            elif isinstance(box, Copy):
                # Discard is just Copy with n=0; len(box.cod) tells us which.
                n_out = len(box.cod)
                if n_out == 0:
                    kinds.append(cls.KIND_DISCARD)
                    callables.append(None)
                    dom_arities.append(len(box.dom))
                    cod_arities.append(0)
                else:
                    kinds.append(cls.KIND_COPY)
                    callables.append(None)
                    dom_arities.append(len(box.dom))
                    cod_arities.append(n_out)
                offsets.append(offset)
            else:
                # Regular box: resolve the op callable from the box name.
                name = box.name
                if isinstance(name, str) and ":" in name:
                    _, op_name = name.split(":", 1)
                    op = ops.get(op_name)
                else:
                    op = ops.get(str(name))
                kinds.append(cls.KIND_BOX)
                callables.append(op)
                dom_arities.append(len(box.dom))
                cod_arities.append(len(box.cod))
                offsets.append(offset)

        return cls(
            initial_arity=initial_arity,
            kinds=tuple(kinds),
            callables=tuple(callables),
            dom_arities=tuple(dom_arities),
            cod_arities=tuple(cod_arities),
            offsets=tuple(offsets),
        )

    def run(self, initial_inputs: tuple[Any, ...]) -> tuple[Any, ...]:
        """Execute the compiled plan.

        Pre-conditions: ``len(initial_inputs) == self.initial_arity``.
        """
        if len(initial_inputs) != self.initial_arity:
            raise ValueError(
                f"expected {self.initial_arity} initial wires, got {len(initial_inputs)}"
            )
        wires: tuple[Any, ...] = tuple(initial_inputs)
        kinds = self.kinds
        callables = self.callables
        dom_arities = self.dom_arities
        cod_arities = self.cod_arities
        offsets = self.offsets
        n = len(kinds)
        # Local aliases for the hot loop -- avoids attribute lookups.
        KIND_BOX = _ExecutionPlan.KIND_BOX
        KIND_SWAP = _ExecutionPlan.KIND_SWAP
        KIND_COPY = _ExecutionPlan.KIND_COPY
        for i in range(n):
            kind = kinds[i]
            offset = offsets[i]
            if kind == KIND_BOX:
                dom_n = dom_arities[i]
                cod_n = cod_arities[i]
                fn = callables[i]  # type: ignore[assignment]
                args = wires[offset : offset + dom_n]
                output = fn(*args)
                if cod_n == 1:
                    wires = wires[:offset] + (output,) + wires[offset + dom_n :]
                else:
                    wires = wires[:offset] + tuple(output) + wires[offset + dom_n :]
            elif kind == KIND_SWAP:
                # Exchange wires[offset] <-> wires[offset + 1].
                w_list = list(wires)
                w_list[offset], w_list[offset + 1] = w_list[offset + 1], w_list[offset]
                wires = tuple(w_list)
            elif kind == KIND_COPY:
                # Duplicate wires[offset] into cod_n copies.
                cod_n = cod_arities[i]
                val = wires[offset]
                copies = (val,) * cod_n
                wires = wires[:offset] + copies + wires[offset + 1 :]
            else:  # KIND_DISCARD
                wires = wires[:offset] + wires[offset + 1 :]
        return wires
