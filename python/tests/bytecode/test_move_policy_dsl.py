"""End-to-end smoke test: PolicyRunner.solve(...) routes through the Move
Policy DSL kernel and returns a PolicySolveResult with DSL fields."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from bloqade.lanes.bytecode._native import (
    LocationAddress,
    PolicyRunner,
    PolicySolveResult,
)

# ── Policy fixtures ──────────────────────────────────────────────────────────

HALT_ONLY_POLICY = """\
def init(root, ctx):
    return None

def step(graph, gs, ctx, lib):
    return halt("solved", "trivial")
"""

HALT_UNSOLVABLE_POLICY = """\
def init(root, ctx):
    return None

def step(graph, gs, ctx, lib):
    return halt("unsolvable", "no solution")
"""

# ── Architecture fixture ─────────────────────────────────────────────────────

ARCH_JSON = json.dumps(
    {
        "version": "2.0",
        "words": [
            {
                "sites": [
                    [0, 0],
                    [1, 0],
                    [2, 0],
                    [3, 0],
                    [4, 0],
                    [0, 1],
                    [1, 1],
                    [2, 1],
                    [3, 1],
                    [4, 1],
                ]
            },
            {
                "sites": [
                    [0, 2],
                    [1, 2],
                    [2, 2],
                    [3, 2],
                    [4, 2],
                    [0, 3],
                    [1, 3],
                    [2, 3],
                    [3, 3],
                    [4, 3],
                ]
            },
        ],
        "zones": [
            {
                "grid": {
                    "x_start": 1.0,
                    "y_start": 2.5,
                    "x_spacing": [2.0, 2.0, 2.0, 2.0],
                    "y_spacing": [2.5, 7.5, 2.5],
                },
                "site_buses": [{"src": [0, 1, 2, 3, 4], "dst": [5, 6, 7, 8, 9]}],
                "word_buses": [{"src": [0], "dst": [1]}],
                "words_with_site_buses": [0, 1],
                "sites_with_word_buses": [5, 6, 7, 8, 9],
                "entangling_pairs": [[0, 1]],
            }
        ],
        "zone_buses": [],
        "modes": [{"name": "default", "zones": [0], "bitstring_order": []}],
    }
)


# ── Helpers ──────────────────────────────────────────────────────────────────


def write_policy(src: str) -> str:
    """Write a policy string to a temp file, return the path (caller deletes)."""
    with tempfile.NamedTemporaryFile("w", suffix=".star", delete=False) as f:
        f.write(src)
        f.flush()
    return f.name


def loc(zone: int, word: int, site: int) -> LocationAddress:
    return LocationAddress(zone_id=zone, word_id=word, site_id=site)


# ── Tests ─────────────────────────────────────────────────────────────────────


class TestPolicyRunnerSolve:
    def test_returns_policy_solve_result(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
            )
            assert isinstance(result, PolicySolveResult)
        finally:
            Path(path).unlink(missing_ok=True)

    def test_policy_file_echoed(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
            )
            assert result.policy_file == path
        finally:
            Path(path).unlink(missing_ok=True)

    def test_policy_status_solved(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
            )
            assert result.policy_status == "solved"
        finally:
            Path(path).unlink(missing_ok=True)

    def test_policy_status_unsolvable(self):
        path = write_policy(HALT_UNSOLVABLE_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
            )
            assert result.policy_status == "unsolvable"
        finally:
            Path(path).unlink(missing_ok=True)

    def test_policy_params_echoed(self):
        path = write_policy(HALT_ONLY_POLICY)
        params = {"e_max": 8, "label": "smoke"}
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
                policy_params=params,
            )
            recovered = json.loads(result.policy_params)
            assert recovered == params
        finally:
            Path(path).unlink(missing_ok=True)

    def test_timeout_kwarg_accepted(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
                timeout_s=10.0,
            )
            assert result.policy_status == "solved"
        finally:
            Path(path).unlink(missing_ok=True)

    def test_max_expansions_kwarg_accepted(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
                max_expansions=500,
            )
            assert result.policy_status == "solved"
        finally:
            Path(path).unlink(missing_ok=True)

    def test_missing_policy_file_raises(self):
        runner = PolicyRunner(ARCH_JSON)
        with pytest.raises(ValueError):
            runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path="/nonexistent/path/policy.star",
            )

    def test_empty_policy_params_when_omitted(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
            )
            assert json.loads(result.policy_params) == {}
        finally:
            Path(path).unlink(missing_ok=True)

    def test_move_layers_empty_for_trivial_halt(self):
        path = write_policy(HALT_ONLY_POLICY)
        try:
            runner = PolicyRunner(ARCH_JSON)
            result = runner.solve(
                initial={},
                target={},
                blocked=[],
                policy_path=path,
            )
            assert result.move_layers == []
        finally:
            Path(path).unlink(missing_ok=True)

    @pytest.mark.parametrize("bad", [(0, 0, 10), (0, 2, 0), (1, 0, 0)])
    @pytest.mark.parametrize("bad_end", ["initial", "target", "both"])
    def test_nonexistent_location_is_unsolvable(
        self, bad: tuple[int, int, int], bad_end: str
    ):
        """The policy claims a solution, but no atom can be at a location the
        architecture does not have, so the policy is not even run."""
        path = write_policy(HALT_ONLY_POLICY)
        here, nowhere = loc(0, 0, 1), loc(*bad)
        initial = {0: loc(0, 0, 0), 1: here if bad_end == "target" else nowhere}
        target = {0: loc(0, 0, 0), 1: here if bad_end == "initial" else nowhere}
        try:
            result = PolicyRunner(ARCH_JSON).solve(
                initial=initial, target=target, blocked=[], policy_path=path
            )
            assert result.policy_status == "unsolvable"
            assert result.move_layers == []
            assert result.nodes_expanded == 0
        finally:
            Path(path).unlink(missing_ok=True)
