"""CNF encoding of "route every atom to its target in at most ``T`` shots".

The encoding is a bounded-horizon planning encoding: one copy of the state
per time ``t = 0..T`` and one copy of the shot controls per step
``s = 0..T-1``, shot ``s`` taking state ``s`` to state ``s + 1``. The
document ``docs/superpowers/specs/2026-12-15-sat-routing-formulation.md``
states it in full; the variable and clause families below use its names.

Variables
---------
``A[q,v,t]``  atom ``q`` is at location ``v`` at time ``t``.
``O[v,t]``    location ``v`` is occupied at time ``t``.
``S[k,s]``    shot ``s`` draws from bus group ``k``.
``C[k,i,s]``  shot ``s`` drives source column ``i`` of group ``k`` (an x tone).
``R[k,j,s]``  shot ``s`` drives source row ``j`` of group ``k`` (a y tone).
``L[l,s]``    lane ``l`` is in shot ``s``: ``L <-> C[col(l)] & R[row(l)]``.
``U[v,s]``    the atom at ``v`` (if any) leaves it in shot ``s``.
``I[s]``      shot ``s`` is idle (no group drawn).

The AOD rectangle is what makes the encoding compact: a shot is the product
of the columns and rows it drives, so ``|cols| + |rows|`` tone variables per
group stand for all ``2^|cols| * 2^|rows|`` rectangles.

Pruning
-------
Every pruning step below removes only assignments no *optimal* plan needs, so
the optimum is unchanged:

* **Distance pruning.** One shot moves an atom along at most one lane, so in
  any plan of length ``T`` atom ``q`` is at time ``t`` somewhere ``v`` with
  ``d(init_q, v) <= t`` and ``d(v, target_q) <= T - t``. ``A[q,v,t]`` exists
  only there.
* **Tight tones.** Dropping from a valid shot every column and row that holds
  no mover leaves a valid shot with the same effect (the mover-tight
  rectangle). So only columns and rows with a cell an atom can occupy get
  tone variables, and a group with no such cell gets no ``S`` variable.
* **Idle at the end.** Idle shots are allowed (so the formula reads "at most
  ``T`` shots") but only after the last real one.

The at-least-one-mover rule (B2) is not encoded: a shot that moves nothing
leaves the state unchanged, so it never appears in a plan of minimal length.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from pysat.card import CardEnc, EncType
from pysat.formula import IDPool

from bloqade.lanes.bytecode._native import LaneAddress

from .model import RoutingInstance

Clause = list[int]


@dataclass(frozen=True)
class EncodingOptions:
    distance_pruning: bool = True
    tight_tones: bool = True
    idle_at_end: bool = True
    location_amo: bool = False
    """Add the redundant "at most one atom per location" constraints."""
    first_cz_by: int | None = None
    """With lookahead: the latest step the current layer's CZ may happen at."""
    required_groups: frozenset[int] | None = None
    """Bus groups every plan must use (the caller vouches for it, e.g. the
    needed flips on family H). Each gets "used at some step"; when the horizon
    equals their number, every step must be one of them, so the rest are
    ruled out. Both are implied constraints: no plan is lost."""
    amo_encoding: int = EncType.seqcounter
    capacity_encoding: int = EncType.seqcounter


@dataclass(frozen=True)
class Shot:
    """One AOD shot of a decoded plan."""

    group: int
    cols: tuple[int, ...]
    rows: tuple[int, ...]
    lanes: tuple[int, ...]
    movers: int


@dataclass(frozen=True)
class Plan:
    shots: tuple[Shot, ...]
    states: tuple[dict[int, int], ...]
    milestones: tuple[int, ...] = ()
    """With lookahead: the step at which the current layer's CZ happens."""
    """``states[t][q]`` = location index of atom ``q`` at time ``t``, as decoded."""

    def lane_addresses(self, lanes: Sequence[object]) -> list[list[LaneAddress]]:
        from .model import Lane

        out: list[list[LaneAddress]] = []
        for shot in self.shots:
            layer: list[LaneAddress] = []
            for li in shot.lanes:
                lane = lanes[li]
                assert isinstance(lane, Lane)
                layer.append(lane.address)
            out.append(layer)
        return out


@dataclass
class Encoding:
    """The CNF for one instance and horizon, with per-family size accounting."""

    instance: RoutingInstance
    horizon: int
    options: EncodingOptions = field(default_factory=EncodingOptions)
    pool: IDPool = field(init=False)
    clauses: list[Clause] = field(init=False, default_factory=list)
    var_families: Counter[str] = field(init=False, default_factory=Counter)
    clause_families: Counter[str] = field(init=False, default_factory=Counter)
    literal_count: int = field(init=False, default=0)
    trivially_unsat: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        self.pool = IDPool()
        self.A: dict[tuple[int, int, int], int] = {}
        self.O: dict[tuple[int, int], int] = {}
        self.S: dict[tuple[int, int], int] = {}
        self.C: dict[tuple[int, int, int], int] = {}
        self.R: dict[tuple[int, int, int], int] = {}
        self.L: dict[tuple[int, int], int] = {}
        self.U: dict[tuple[int, int], int] = {}
        self.I: dict[int, int] = {}
        self.Y: dict[tuple[int, int, int], int] = {}
        self.Z: dict[int, int] = {}
        self._build()

    # ── bookkeeping ──────────────────────────────────────────────

    def _var(self, family: str, key: tuple[object, ...]) -> int:
        self.var_families[family] += 1
        return self.pool.id((family, *key))

    def _add(self, family: str, clause: Clause) -> None:
        self.clauses.append(clause)
        self.clause_families[family] += 1
        self.literal_count += len(clause)

    def _atmost(self, family: str, lits: Sequence[int], bound: int, enc: int) -> None:
        if len(lits) <= bound:
            return
        if bound == 1 and len(lits) <= 4:
            enc = EncType.pairwise
        top = self.pool.top
        cnf = CardEnc.atmost(
            lits=list(lits), bound=bound, vpool=self.pool, encoding=enc
        )
        self.var_families[family + "_aux"] += self.pool.top - top
        for clause in cnf.clauses:
            self._add(family, list(clause))

    @property
    def num_vars(self) -> int:
        return self.pool.top

    @property
    def num_clauses(self) -> int:
        return len(self.clauses)

    # ── construction ─────────────────────────────────────────────

    def _domains(self) -> list[dict[int, list[int]]] | None:
        """``dom[t][q]`` = locations atom ``q`` may occupy at time ``t``.

        A paired atom's goal side is the set of slot locations its pair can
        reach together within the horizon (:meth:`RoutingInstance.pair_finals`).
        """
        inst, model, T = self.instance, self.instance.model, self.horizon
        free = [v for v in range(len(model.locations)) if v not in inst.blocked]
        finals = inst.pair_finals(T) if inst.pairs else {}
        if finals is None:
            return None
        dom: list[dict[int, list[int]]] = [{} for _ in range(T + 1)]
        for q in inst.qubits:
            d0 = model.distances(inst.initial[q], inst.blocked)
            goal = inst.target.get(q)
            dT: list[int | None] | None
            if goal is not None:
                dT = model.distances(goal, inst.blocked, reverse=True)
            elif q in finals:
                dT = model.distances_to_set(finals[q], inst.blocked)
            else:
                dT = None
            for t in range(T + 1):
                vs: list[int] = []
                for v in free:
                    a = d0[v]
                    if a is None:
                        continue
                    if self.options.distance_pruning and a > t:
                        continue
                    if dT is not None:
                        b = dT[v]
                        if b is None:
                            continue
                        if self.options.distance_pruning and b > T - t:
                            continue
                    vs.append(v)
                if q in finals and t == T:
                    vs = [v for v in vs if v in finals[q]]
                if not vs:
                    return None
                dom[t][q] = vs
            if goal is not None and goal not in dom[T][q]:
                return None
        return dom

    def _layer_goal(
        self,
        pairs: tuple[tuple[int, int], ...],
        t: int,
        dom: list[dict[int, list[int]]],
        tag: str,
        guard: int | None = None,
    ) -> None:
        """At step ``t``: each pair fills one slot (either order) and no two
        spectators of this layer share one. With ``guard``, only when it holds."""
        inst, model = self.instance, self.instance.model
        off = [] if guard is None else [-guard]
        for p, (a, b) in enumerate(pairs):
            options: list[int] = []
            for k, (u, v) in enumerate(model.slots):
                for o, (x, y) in enumerate(((u, v), (v, u))):
                    ax, by = self.A.get((a, x, t)), self.A.get((b, y, t))
                    if ax is None or by is None:
                        continue
                    yv = self._var("Y", (tag, p, k, o, t))
                    self.Y[p, k, o] = yv
                    self._add("pair_goal", [-yv, ax])
                    self._add("pair_goal", [-yv, by])
                    options.append(yv)
            # Empty options: unsatisfiable (or, guarded, this step is ruled out).
            self._add("pair_goal", [*off, *options])
        so: dict[int, int] = {}
        for q in inst.spectators_of(pairs):
            for v in dom[t][q]:
                if v in model.partner_of:
                    if v not in so:
                        so[v] = self._var("SO", (tag, v, t))
                    self._add("spectator", [-self.A[q, v, t], so[v]])
        for u, v in model.slots:
            if u in so and v in so:
                self._add("spectator", [*off, -so[u], -so[v]])

    def _lookahead(self, dom: list[dict[int, list[int]]]) -> None:
        """The current layer's CZ at some step ``tau`` (``Z[tau]``), the next at ``T``."""
        inst, T = self.instance, self.horizon
        self._layer_goal(inst.next_pairs, T, dom, "next")
        first = inst.pairs_lower_bound(inst.pairs) or 0
        last = (
            T if self.options.first_cz_by is None else min(T, self.options.first_cz_by)
        )
        choices: list[int] = []
        for tau in range(first, last + 1):
            z = self._var("Z", (tau,))
            self.Z[tau] = z
            self._layer_goal(inst.pairs, tau, dom, "now", guard=z)
            choices.append(z)
        self._add("cz_time", choices)

    def _build(self) -> None:
        inst, T = self.instance, self.horizon
        dom = self._domains()
        if dom is None:
            self.trivially_unsat = True
            self._add("unreachable", [])
            return
        qubits = inst.qubits

        # State variables and occupancy.
        cand: list[set[int]] = []
        for t in range(T + 1):
            here: set[int] = set()
            for q in qubits:
                for v in dom[t][q]:
                    self.A[q, v, t] = self._var("A", (q, v, t))
                    here.add(v)
            cand.append(here)
            for v in sorted(here):
                self.O[v, t] = self._var("O", (v, t))
            for q in qubits:
                for v in dom[t][q]:
                    self._add("occupancy", [-self.A[q, v, t], self.O[v, t]])

        for q in qubits:
            self._add("init", [self.A[q, inst.initial[q], 0]])
            if q in inst.target:
                self._add("goal", [self.A[q, inst.target[q], T]])
            for t in range(1, T + 1):
                lits = [self.A[q, v, t] for v in dom[t][q]]
                self._atmost("atom_amo", lits, 1, self.options.amo_encoding)
        if self.options.location_amo:
            for t in range(T + 1):
                for v in sorted(cand[t]):
                    lits = [self.A[q, v, t] for q in qubits if (q, v, t) in self.A]
                    self._atmost("location_amo", lits, 1, self.options.amo_encoding)

        if inst.next_pairs:
            self._lookahead(dom)
        elif inst.pairs:
            self._layer_goal(inst.pairs, T, dom, "now")

        for s in range(T):
            self._build_shot(s, cand[s], dom)

        if self.options.idle_at_end:
            for s in range(T - 1):
                self._add("idle", [-self.I[s], self.I[s + 1]])

        required = self.options.required_groups
        if required is not None:
            for g in sorted(required):
                self._add(
                    "required_group",
                    [self.S[g, s] for s in range(T) if (g, s) in self.S],
                )
            if T == len(required):
                for (g, s), var in self.S.items():
                    if g not in required:
                        self._add("required_group", [-var])

    def _build_shot(
        self, s: int, here: set[int], dom: list[dict[int, list[int]]]
    ) -> None:
        inst, model = self.instance, self.instance.model
        blocked = inst.blocked
        sel_lits: list[int] = []
        lanes_from: dict[int, list[int]] = {}
        step_lanes: list[int] = []

        for group in model.groups:
            k = group.index
            # A column/row is worth a tone only if it holds a cell an atom can
            # occupy now (tight tones); otherwise every column/row of the group.
            if self.options.tight_tones:
                mover_cells = {
                    (model.lanes[li].col, model.lanes[li].row)
                    for li in group.lanes
                    if model.lanes[li].src in here
                }
                if not mover_cells:
                    continue
                cols = sorted({c for c, _ in mover_cells})
                rows = sorted({r for _, r in mover_cells})
            else:
                if not any(model.lanes[li].src in here for li in group.lanes):
                    continue
                cols = list(range(len(group.xs)))
                rows = list(range(len(group.ys)))

            sk = self._var("S", (k, s))
            self.S[k, s] = sk
            sel_lits.append(sk)
            ck = {i: self._var("C", (k, i, s)) for i in cols}
            rk = {j: self._var("R", (k, j, s)) for j in rows}
            for i in cols:
                self.C[k, i, s] = ck[i]
                self._add("tone_link", [-ck[i], sk])
            for j in rows:
                self.R[k, j, s] = rk[j]
                self._add("tone_link", [-rk[j], sk])
            self._add("nonempty", [-sk, *ck.values()])
            self._add("nonempty", [-sk, *rk.values()])

            # S5 / B1 / blocked-destination D2: a hole cell may not be in the
            # rectangle, so its column and row are never driven together.
            usable: dict[tuple[int, int], int] = {}
            for i in cols:
                for j in rows:
                    li = group.cell_lane.get((i, j))
                    if li is None:
                        self._add("hole", [-ck[i], -rk[j]])
                        continue
                    lane = model.lanes[li]
                    if lane.src in blocked or lane.dst in blocked:
                        self._add("hole", [-ck[i], -rk[j]])
                        continue
                    usable[i, j] = li

            # Lane variables, only where a lane's activation can matter: its
            # source may hold an atom (it moves) or its destination may (D2).
            for (i, j), li in usable.items():
                lane = model.lanes[li]
                if lane.src not in here and lane.dst not in here:
                    continue
                lv = self._var("L", (li, s))
                self.L[li, s] = lv
                step_lanes.append(li)
                self._add("lane_def", [-lv, ck[i]])
                self._add("lane_def", [-lv, rk[j]])
                self._add("lane_def", [lv, -ck[i], -rk[j]])
                if lane.src in here:
                    lanes_from.setdefault(lane.src, []).append(li)

            # Capacity (B3): at most cap.x columns and cap.y rows.
            if model.capacity is not None:
                cx, cy = model.capacity
                self._atmost(
                    "capacity", list(ck.values()), cx, self.options.capacity_encoding
                )
                self._atmost(
                    "capacity", list(rk.values()), cy, self.options.capacity_encoding
                )

        # S3: one bus group per shot.
        self._atmost("one_group", sel_lits, 1, self.options.amo_encoding)
        if self.options.idle_at_end:
            iv = self._var("I", (s,))
            self.I[s] = iv
            self._add("idle", [iv, *sel_lits])
            for sk in sel_lits:
                self._add("idle", [-iv, -sk])

        # Destination rule (D2): a lane landing on an occupied location is in
        # the shot only if that location's occupant leaves on the same group's
        # lane from it (a conveyor chain); filler lanes included.
        for li in step_lanes:
            lv = self.L[li, s]
            lane = model.lanes[li]
            if lane.dst not in here:
                continue
            group = model.groups[lane.group]
            succ = group.lane_from.get(lane.dst)
            succ_var = self.L.get((succ, s)) if succ is not None else None
            clause = [-lv, -self.O[lane.dst, s]]
            if succ_var is not None:
                clause.append(succ_var)
            self._add("destination", clause)

        # Vacate: U[v,s] <-> OR of the lanes leaving v in this shot.
        for v in sorted(here):
            outs = [self.L[li, s] for li in lanes_from.get(v, [])]
            if not outs:
                continue
            uv = self._var("U", (v, s))
            self.U[v, s] = uv
            self._add("vacate_def", [-uv, *outs])
            for lv in outs:
                self._add("vacate_def", [-lv, uv])

        # Transitions: movement along an active lane, frame axiom otherwise.
        for q in inst.qubits:
            for v in dom[s][q]:
                a = self.A[q, v, s]
                for li in lanes_from.get(v, []):
                    lane = model.lanes[li]
                    nxt = self.A.get((q, lane.dst, s + 1))
                    clause = [-a, -self.L[li, s]]
                    if nxt is not None:
                        clause.append(nxt)
                    self._add("move", clause)
                stay = self.A.get((q, v, s + 1))
                clause = [-a]
                if (v, s) in self.U:
                    clause.append(self.U[v, s])
                if stay is not None:
                    clause.append(stay)
                self._add("frame", clause)

    # ── decoding ─────────────────────────────────────────────────

    def decode(self, assignment: Iterable[int]) -> Plan:
        """Read the plan out of a satisfying assignment.

        Each shot is reported mover-tight: columns and rows without a moving
        atom are dropped, which leaves a valid shot with the same effect.
        """
        true = {lit for lit in assignment if lit > 0}
        model, T = self.instance.model, self.horizon
        states: list[dict[int, int]] = [{} for _ in range(T + 1)]
        for (q, v, t), var in self.A.items():
            if var in true:
                assert q not in states[t], f"atom {q} in two places at t={t}"
                states[t][q] = v
        shots: list[Shot] = []
        for s in range(T):
            chosen = [k for (k, ss), var in self.S.items() if ss == s and var in true]
            if not chosen:
                continue
            assert len(chosen) == 1, chosen
            k = chosen[0]
            group = model.groups[k]
            cols = [
                i
                for (kk, i, ss), var in self.C.items()
                if kk == k and ss == s and var in true
            ]
            rows = [
                j
                for (kk, j, ss), var in self.R.items()
                if kk == k and ss == s and var in true
            ]
            occupied = set(states[s].values())
            cells = [(i, j) for i in cols for j in rows]
            for cell in cells:
                assert cell in group.cell_lane, f"hole {cell} in shot {s}"
            moving = [
                c for c in cells if model.lanes[group.cell_lane[c]].src in occupied
            ]
            tcols = tuple(sorted({i for i, _ in moving}))
            trows = tuple(sorted({j for _, j in moving}))
            lanes = tuple(group.cell_lane[i, j] for i in tcols for j in trows)
            shots.append(Shot(k, tcols, trows, lanes, len(moving)))
        milestones = (
            (min(tau for tau, z in self.Z.items() if z in true),) if self.Z else ()
        )
        return Plan(tuple(shots), tuple(states), milestones)
