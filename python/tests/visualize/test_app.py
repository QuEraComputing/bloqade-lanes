"""The deprecated ``DebuggerController``; delete with it in 0.15.0.

The stepper behaviour itself is covered in ``test_stepper.py`` against the
private ``StepperController`` that outlives it.
"""

import warnings
from dataclasses import dataclass, field
from unittest.mock import MagicMock

import pytest

from bloqade.lanes.visualize._stepper import StepperController
from bloqade.lanes.visualize.app import DebuggerController


# Shaped like the controllers in ``bloqade.gemini.visualize.debug``: a dataclass
# subclass constructed with positional arguments.
@dataclass
class _DataclassController(DebuggerController):
    num_steps: int
    step_index: int = field(default=0, init=False)
    prev_called: bool = field(default=False, init=False)

    def on_prev(self, event):
        self.prev_called = True


def test_subclass_instantiation_warns() -> None:
    with pytest.deprecated_call(match=r"removed in bloqade-lanes 0\.15\.0") as record:
        controller = _DataclassController(5)

    assert "plotly_debugger" in str(record[0].message)
    # The warning points at the caller, not at the deprecation machinery.
    assert record[0].filename == __file__
    # The arguments still reach the dataclass __init__.
    assert controller.num_steps == 5


def test_deprecated_subclass_still_steps() -> None:
    with pytest.deprecated_call():
        controller = _DataclassController(3)

    assert isinstance(controller, StepperController)
    controller.on_key(MagicMock(key="left"))
    assert controller.prev_called


def test_private_stepper_does_not_warn() -> None:
    """The entropy-tree viewer builds on the private base, so it stays quiet."""

    class Quiet(StepperController):
        pass

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Quiet()
