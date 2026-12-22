from typing import cast

import pytest
from benchmarks.cli import (
    MAX_LOGICAL_QUBITS,
    _apply_architecture_mode,
    _filter_jobs_for_logical_capacity,
    _filter_jobs_for_logical_compatibility,
)
from benchmarks.harness.models import BenchmarkJob, StrategyConfig
from benchmarks.kernels import BENCHMARK_CASES, SIZE_BUCKETS, select_benchmark_cases
from benchmarks.kernels._logical import logical_kernel

from bloqade.lanes.analysis.placement import PlacementStrategyABC
from bloqade.lanes.dialects import steane713


def test_benchmark_registry_has_unique_callable_cases():
    assert BENCHMARK_CASES
    case_ids = [case.case_id for case in BENCHMARK_CASES]
    assert len(case_ids) == len(set(case_ids))
    assert all(callable(case.kernel) for case in BENCHMARK_CASES)


def _suite_cases(architecture_mode: str):
    """The cases ``--architecture <mode>`` runs, through the CLI's own filters."""
    strategy = StrategyConfig(
        strategy_id="stub",
        backend="python",
        generator_id="heuristic",
        build_placement_strategy=lambda: cast(PlacementStrategyABC, object()),
    )
    jobs = [BenchmarkJob(case=case, strategy=strategy) for case in BENCHMARK_CASES]
    jobs = _apply_architecture_mode(jobs, architecture_mode=architecture_mode)
    if architecture_mode == "logical":
        jobs = _filter_jobs_for_logical_compatibility(jobs)
        jobs = _filter_jobs_for_logical_capacity(
            jobs, max_logical_qubits=MAX_LOGICAL_QUBITS
        )
    return [job.case for job in jobs]


def test_every_logical_suite_case_has_a_logical_kernel():
    # The logical pipeline accepts only the Gemini logical terminal_measure,
    # which the squin kernel cannot express; without a variant the case
    # would compile its physical measurement and fail validation.
    cases = _suite_cases("logical")
    assert cases
    for case in cases:
        assert case.logical_kernel is not None, case.case_id
        assert case.logical_kernel.dialects is logical_kernel
        assert case.active_kernel is case.logical_kernel
        assert any(
            isinstance(stmt, steane713.stmts.TerminalLogicalMeasurement)
            for stmt in case.logical_kernel.callable_region.walk()
        ), case.case_id


def test_physical_suite_compiles_the_squin_kernel():
    cases = _suite_cases("physical")
    assert len(cases) == len(BENCHMARK_CASES)
    assert all(case.active_kernel is case.kernel for case in cases)


def test_case_selector_without_filter_returns_all_cases():
    assert select_benchmark_cases(None) == BENCHMARK_CASES


def test_case_selector_returns_requested_case_id():
    case_id = BENCHMARK_CASES[0].case_id
    selected = select_benchmark_cases({case_id})
    assert [case.case_id for case in selected] == [case_id]


def test_case_selector_supports_bucket_selectors():
    bucket = SIZE_BUCKETS[0]
    selected = select_benchmark_cases({bucket})
    all_cases = select_benchmark_cases(None)
    assert selected
    assert len(selected) < len(all_cases)


def test_case_selector_rejects_unknown_selector():
    with pytest.raises(ValueError, match="Unknown case selector"):
        select_benchmark_cases({"definitely_not_a_kernel"})
