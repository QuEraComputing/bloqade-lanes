"""Simulate lanes' Steane [[7,1,3]] encoder and check the state it prepares.

``steane7_initialize_broadcast`` is built from ``ilist.foldl``, closures nested
under ``ilist.map``, and a ``range(len(theta))`` loop. These are the constructs
whose lowering kirin changes most between releases. Other tests only count the
statements the encoder unrolls to, so a mis-wired CZ or a wrong loop-carried
value would still pass them. These tests check the stabilizers and logical
operators of the simulated state instead, both as written and after the
``AggressiveUnroll`` that the pipelines apply.
"""

import math

import numpy as np
import pytest
from bloqade.pyqrack.device import StackMemorySimulator
from bloqade.rewrite.passes import AggressiveUnroll
from kirin import ir
from kirin.dialects import ilist

from bloqade import squin
from bloqade.lanes.arch.gemini.logical import steane7_initialize
from bloqade.lanes.arch.gemini.logical.upstream import steane7_initialize_broadcast

# Supports of the code's stabilizer generators, in block-local qubit order. The
# code is CSS and self-dual, so the X and Z generators share them.
STABILIZER_SUPPORTS = [(0, 1, 2, 3), (1, 2, 4, 5), (0, 1, 4, 6)]
BLOCK = 7
# pyqrack-cpu simulates in single precision. A wiring error moves an expectation
# to 0 or -1, so this tolerance loses nothing.
TOL = 1e-4


def _state(kernel: ir.Method, unroll: bool) -> np.ndarray:
    if unroll:
        AggressiveUnroll(kernel.dialects).fixpoint(kernel)
    return np.asarray(StackMemorySimulator().state_vector(kernel))


def _expectation(state: np.ndarray, pauli: str, qubits) -> float:
    """<P^{qubits}>, with simulator qubit k on bit k of the basis index."""
    index = np.arange(state.size)
    mask = sum(1 << q for q in qubits)
    if pauli == "Z":
        parity = (np.bitwise_count(index & mask) % 2).astype(np.int64)
        return float(np.sum(np.abs(state) ** 2 * (1 - 2 * parity)))
    assert pauli == "X"
    return float(np.real(np.vdot(state, state[index ^ mask])))


def _assert_code_state(state: np.ndarray, offset: int) -> None:
    for support in STABILIZER_SUPPORTS:
        qubits = [offset + q for q in support]
        for pauli in "XZ":
            assert _expectation(state, pauli, qubits) == pytest.approx(1, abs=TOL)


def _logical(state: np.ndarray, pauli: str, offset: int) -> float:
    return _expectation(state, pauli, range(offset, offset + BLOCK))


@pytest.mark.parametrize("unroll", [False, True], ids=["as-written", "unrolled"])
@pytest.mark.parametrize(
    "theta, phi, pauli, expected",
    [
        (0.0, 0.0, "Z", 1),
        (math.pi, 0.0, "Z", -1),
        (math.pi / 2, 0.0, "X", 1),
        (math.pi / 2, math.pi, "X", -1),
    ],
)
def test_prepares_logical_state(theta, phi, pauli, expected, unroll):
    @squin.kernel
    def kernel():
        q = squin.qalloc(7)
        steane7_initialize(theta, phi, 0.0, q)

    state = _state(kernel, unroll)
    _assert_code_state(state, offset=0)
    assert _logical(state, pauli, offset=0) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("unroll", [False, True], ids=["as-written", "unrolled"])
def test_broadcast_encodes_each_block_with_its_own_angles(unroll):
    """Two blocks with different angles, which exercises the transpose in the
    broadcast's wiring: each block must be its own code block, with its own
    angles."""

    @squin.kernel
    def kernel():
        a = squin.qalloc(7)
        b = squin.qalloc(7)
        steane7_initialize_broadcast(
            ilist.IList([math.pi, math.pi / 2]),
            ilist.IList([0.0, math.pi]),
            ilist.IList([0.0, 0.0]),
            ilist.IList([a, b]),
        )

    state = _state(kernel, unroll)
    _assert_code_state(state, offset=0)
    _assert_code_state(state, offset=BLOCK)
    assert _logical(state, "Z", offset=0) == pytest.approx(-1, abs=TOL)
    assert _logical(state, "X", offset=BLOCK) == pytest.approx(-1, abs=TOL)
