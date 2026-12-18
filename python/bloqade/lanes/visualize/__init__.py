"""The entropy-tree search viewer.

Architecture drawing (``ArchVisualizer``) and the step-by-step debuggers for
move programs (``debugger``, ``animated_debugger``, ``plotly_debugger``) live in
``bloqade.gemini.visualize``, in the ``bloqade`` distribution. The matplotlib
ones build on :class:`bloqade.lanes.visualize.app.DebuggerController`, which is
deprecated and removed in 0.15.0; ``plotly_debugger`` replaces them.
"""
