"""The matplotlib move-program stepper.

**Deprecated since 0.14.1**, and removed in 0.15.0. ``DebuggerController`` is
the base of the matplotlib debuggers in ``bloqade.gemini.visualize``
(``debugger`` and ``animated_debugger``); ``plotly_debugger`` there replaces
them. Instantiating a ``DebuggerController`` subclass warns.
"""

from deprecated import deprecated

from bloqade.lanes.visualize._stepper import StepperController

__all__ = ["DebuggerController"]


@deprecated(
    version="0.14.1",
    reason=(
        "The matplotlib move-program debugger is deprecated and will be removed "
        "in bloqade-lanes 0.15.0. Use bloqade.gemini.visualize.plotly_debugger "
        "instead."
    ),
)
class DebuggerController(StepperController):
    """Base class for matplotlib step-through debuggers.

    .. deprecated:: 0.14.1
        Removed in 0.15.0. Use ``bloqade.gemini.visualize.plotly_debugger``.
    """
