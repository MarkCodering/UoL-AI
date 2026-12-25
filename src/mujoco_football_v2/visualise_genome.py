"""Render a recurrent football-controller genome as a Graphviz diagram.

For example:
    python visualise_genome.py champions/cycle_0044/blue.json --output blue.svg
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

try:
    from graphviz import Digraph
except ImportError:  # Let the command give an actionable installation hint.
    Digraph = None

from genome import Genome


RENDER_FORMATS = {"svg", "png", "pdf", "dot"}
STATEFUL_FUNCTIONS = {
    "integrate", "differentiate", "smooth", "memory",
    "oscillate_wave", "oscillate_saw",
}


def format_number(value: float) -> str:
    """Return a compact signed number suitable for an edge label."""
    return f"{value:+.2f}"


def edge_attributes(weight: float, *, recurrent: bool = False) -> dict[str, str]:
    """Encode sign, magnitude and recurrent timing in one readable edge."""
    colour = "#1976d2" if weight >= 0 else "#c62828"
    attributes = {
        "color": colour,
        "fontcolor": colour,
        "penwidth": f"{1.0 + min(abs(weight), 3.0):.2f}",
        "label": f"× {format_number(weight)}",
    }
    if recurrent:
        attributes["style"] = "dashed"
        attributes["label"] = f"t−1 × {format_number(weight)}"
    return attributes


def build_graph(genome: Genome, title: str = "Football controller") -> "Digraph":
    """Build, but do not render, a complete graph for a validated genome."""
    if Digraph is None:
        raise RuntimeError("Python package 'graphviz' is not installed; run: pip install graphviz")

    genome.validate()
    graph = Digraph("football_controller", strict=False)
    graph.attr(
        rankdir="LR", splines="spline", overlap="false", pad="0.35",
        bgcolor="white", labelloc="t",
        label=(f"{title}\\n{len(genome.input_names)} inputs · "
               f"{len(genome.neurons)} recurrent neurons · "
               f"{len(genome.output_names)} outputs"),
        fontsize="20", fontname="Helvetica",
    )
    graph.attr("node", fontname="Helvetica", fontsize="11", margin="0.08")
    graph.attr("edge", fontname="Helvetica", fontsize="9", arrowsize="0.7")

    used_inputs = {
        edge.index
        for neuron in genome.neurons
        for edge in neuron.inputs
        if edge.source == "input"
    }

    with graph.subgraph(name="cluster_inputs") as inputs:
        inputs.attr(label="Sensor inputs", color="#90a4ae", style="rounded")
        for index, name in enumerate(genome.input_names):
            used = index in used_inputs
            inputs.node(
                f"input_{index}", name, shape="box", style="rounded,filled",
                fillcolor="#e3f2fd" if used else "#f3f5f6",
                color="#1976d2" if used else "#b0bec5",
                fontcolor="#263238" if used else "#90a4ae",
            )

    with graph.subgraph(name="cluster_brain") as brain:
        brain.attr(label="Synchronous recurrent brain", color="#8e24aa", style="rounded")
        for index, neuron in enumerate(genome.neurons):
            stateful = neuron.function in STATEFUL_FUNCTIONS
            brain.node(
                f"neuron_{index}", f"N{index}:\\n{neuron.function}",
                shape="doublecircle" if stateful else "ellipse", style="filled",
                fillcolor="#fce4ec" if stateful else "#f3e5f5",
                color="#ad1457" if stateful else "#8e24aa",
            )

    with graph.subgraph(name="cluster_outputs") as outputs:
        outputs.attr(label="Wheel outputs", color="#546e7a", style="rounded")
        for index, output in enumerate(genome.outputs):
            outputs.node(
                f"output_{index}",
                f"{genome.output_names[index]}\\nbias {format_number(output.bias)}",
                shape="box", style="rounded,filled", fillcolor="#eceff1", color="#455a64",
            )

    # Each constant is deliberately a separate diamond: the same numerical
    # value on two edges is two independently mutable genes, not a shared node.
    for target_index, neuron in enumerate(genome.neurons):
        for edge_index, edge in enumerate(neuron.inputs):
            target = f"neuron_{target_index}"
            if edge.source == "input":
                source = f"input_{edge.index}"
                graph.edge(source, target, **edge_attributes(edge.weight))
            elif edge.source == "neuron":
                source = f"neuron_{edge.index}"
                graph.edge(source, target, **edge_attributes(edge.weight, recurrent=True))
            else:
                source = f"constant_{target_index}_{edge_index}"
                graph.node(
                    source, f"const\\n{format_number(edge.value)}", shape="diamond",
                    style="filled", fillcolor="#fff8e1", color="#f9a825", fontsize="9",
                )
                graph.edge(source, target, **edge_attributes(edge.weight))

    for index, output in enumerate(genome.outputs):
        graph.edge(
            f"neuron_{output.neuron}", f"output_{index}",
            **edge_attributes(output.weight),
        )
    return graph


def resolve_output_path(genome_path: Path, requested: Path | None) -> Path:
    """Choose the requested output or a sibling SVG with a clear name."""
    output = requested or genome_path.with_name(f"{genome_path.stem}_network.svg")
    if output.suffix.lower().lstrip(".") not in RENDER_FORMATS:
        supported = ", ".join(sorted(RENDER_FORMATS))
        raise ValueError(f"Output must end in one of: {supported}")
    return output


def render_graph(graph: "Digraph", output: Path) -> Path:
    """Write DOT directly or invoke Graphviz to produce a requested format."""
    output_format = output.suffix.lower().lstrip(".")
    if output_format == "dot":
        output.write_text(graph.source)
        return output
    if shutil.which("dot") is None:
        raise RuntimeError("Graphviz executable 'dot' was not found on PATH; install Graphviz first")
    graph.format = output_format
    rendered = graph.render(
        filename=output.stem, directory=str(output.parent), cleanup=True,
        quiet=True,
    )
    return Path(rendered)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("genome", type=Path, help="Compatible football-controller JSON genome.")
    parser.add_argument(
        "--output", type=Path,
        help="Output .svg, .png, .pdf, or .dot path (default: sibling *_network.svg).",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        genome = Genome.load(args.genome)
        output = resolve_output_path(args.genome, args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        result = render_graph(build_graph(genome, args.genome.name), output)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    print(f"Rendered {len(genome.neurons)}-neuron controller to {result}")


if __name__ == "__main__":
    main()
