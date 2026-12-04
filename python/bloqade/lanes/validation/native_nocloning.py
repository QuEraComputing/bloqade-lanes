"""No-cloning validation for the flat ``native.gate`` IR.

**Why this exists.** bloqade-circuit already ships the check this needs:
``FlatKernelNoCloningValidation`` runs ``AddressAnalysis`` and reports any gate
that names the same qubit twice. Its per-statement impls, however, are
registered (under ``validate.nocloning.flatkernel``) only for the *squin*
``gate`` and ``noise`` dialects. ``bloqade.native.dialects.gate`` -- ``R``,
``Rz``, ``CZ`` -- has none, so on the IR the physical pipeline actually has in
hand after ``SquinToNative`` + ``AggressiveUnroll`` the upstream pass walks
every gate and reports nothing.

Running the upstream pass earlier, on the squin kernel, is not a substitute:
it only sees gates in a kernel that is already flat, and a plain
``@squin.kernel`` reaches the pipeline with every gate behind a stdlib
``invoke`` (``squin.broadcast.x`` and friends). The post-unroll native window is
the one point at which every physical kernel is flat.

So this module reuses the upstream analysis unchanged -- its ``AddressAnalysis``
frame, its error collection and message, its pass name -- and only backfills
the missing native-gate impls. They are registered under a lanes-owned key
that the analysis subclass consults *before* the upstream key, so squin and
noise statements keep resolving to the upstream impls, and a future upstream
registration of native impls cannot collide with these at import time (kirin
raises on a duplicate ``(dialect, key)`` registration).

The impls are a gap in bloqade-circuit, not lanes logic, and are written to be
lifted there as-is. Once bloqade-circuit registers native-gate impls for
``validate.nocloning.flatkernel``, delete this module and run
``FlatKernelNoCloningValidation`` directly.

``qubit.stmts.Measure`` is deliberately not covered here: a qubit repeated in
the terminal measure is ``PhysicalTerminalMeasurementValidation``'s concern
(QuEraComputing/bloqade-lanes#1191).
"""

from __future__ import annotations

from dataclasses import dataclass

from bloqade.analysis.address.lattice import AddressReg
from bloqade.analysis.validation.simple_nocloning import (
    FlatKernelNoCloningValidation,
    _FlatKernelNoCloningAnalysis,
)
from bloqade.native.dialects import gate as native_gate
from kirin import interp, ir
from kirin.analysis import ForwardFrame
from kirin.lattice import EmptyLattice

_NATIVE_KEY = "lanes.validate.nocloning.native"


class _NativeNoCloningAnalysis(_FlatKernelNoCloningAnalysis):
    """The upstream analysis, with native-gate impls consulted first."""

    # Spelled out rather than spread from the parent: kirin has already
    # appended "abstract" to the parent's keys and appends it again here.
    keys = (_NATIVE_KEY, "validate.nocloning.flatkernel")

    def report_repeated_qubits(
        self, stmt: ir.Statement, *registers: ir.SSAValue
    ) -> None:
        """Report ``stmt`` if its ``registers``, taken together, repeat a qubit.

        One combined list, as upstream does for squin's ``ControlledGate``: a
        qubit repeated within one register or shared between two is the same
        violation. A register ``AddressAnalysis`` could not resolve -- a kernel
        argument, say -- cannot be judged, and is skipped as upstream skips it.
        """
        # run() computes the address frame before any impl can fire. Driving
        # the analysis some other way would silently pass every gate, so fail
        # loudly instead (ValidationSuite reports it as a validation error).
        assert self._address_frame is not None, "address analysis has not run"

        addrs: list[int] = []
        for register in registers:
            reg = self._address_frame.get(register)
            if not isinstance(reg, AddressReg):
                return
            addrs.extend(reg.data)

        if len(addrs) != len(set(addrs)):
            self.collect_errors(stmt, addrs)


@native_gate.dialect.register(key=_NATIVE_KEY)
class _NativeGateMethods(interp.MethodTable):
    @interp.impl(native_gate.stmts.R)
    @interp.impl(native_gate.stmts.Rz)
    def single_qubit_gate(
        self,
        interp_: _NativeNoCloningAnalysis,
        frame: ForwardFrame[EmptyLattice],
        stmt: native_gate.stmts.R | native_gate.stmts.Rz,
    ):
        interp_.report_repeated_qubits(stmt, stmt.qubits)

    @interp.impl(native_gate.stmts.CZ)
    def cz(
        self,
        interp_: _NativeNoCloningAnalysis,
        frame: ForwardFrame[EmptyLattice],
        stmt: native_gate.stmts.CZ,
    ):
        interp_.report_repeated_qubits(stmt, stmt.controls, stmt.targets)


@dataclass
class NativeNoCloningValidation(FlatKernelNoCloningValidation):
    """``FlatKernelNoCloningValidation`` that also covers ``native.gate``.

    Run it on the flat post-unroll IR. Every gate that names a qubit more
    than once is reported, not just the first.
    """

    def run(
        self, method: ir.Method
    ) -> tuple[ForwardFrame[EmptyLattice], list[ir.ValidationError]]:
        analysis = _NativeNoCloningAnalysis(method.dialects)
        frame, _ = analysis.run(method)

        self._analysis = analysis
        return frame, analysis.get_validation_errors()
