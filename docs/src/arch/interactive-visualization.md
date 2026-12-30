# Interactive Visualization and HTML Export

The architecture visualizer, `ArchVisualizer`, has moved to the `bloqade`
distribution. Import it from `bloqade.gemini.visualize.arch`:

```python
from bloqade.lanes.arch.gemini.physical import get_arch_spec

from bloqade.gemini.visualize.arch import ArchVisualizer

figure = ArchVisualizer(get_arch_spec()).plot_interactive()
figure.write_html("architecture.html")
```

Follow the [architecture customization tutorial](https://bloqade.quera.com/docs/compile/defining-architectures/customizing-an-architecture/)
to visualize a layout before and after adding transport buses. For the supported
HTML export options and JavaScript checks, see the
[export guide](https://github.com/QuEraComputing/bloqade/blob/main/docs/digital/examples/arch/interactive_visualization.md).
