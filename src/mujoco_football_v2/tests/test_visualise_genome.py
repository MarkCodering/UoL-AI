import tempfile
import unittest
from pathlib import Path

from genome import Genome
from visualise_genome import build_graph, render_graph, resolve_output_path


HERE = Path(__file__).resolve().parents[1]
SAMPLE = HERE / "evolution-output/20261106-153227/champions/cycle_0044/blue.json"


class GenomeVisualisationTests(unittest.TestCase):
    def setUp(self):
        self.genome = Genome.load(SAMPLE)

    def test_dot_contains_all_controller_parts_and_edge_styles(self):
        source = build_graph(self.genome, SAMPLE.name).source
        for index, name in enumerate(self.genome.input_names):
            self.assertIn(f"input_{index}", source)
            self.assertIn(name, source)
        for index in range(len(self.genome.neurons)):
            self.assertIn(f"neuron_{index}", source)
        for index, name in enumerate(self.genome.output_names):
            self.assertIn(f"output_{index}", source)
            self.assertIn(name, source)
        self.assertIn("constant_", source)
        self.assertIn("style=dashed", source)
        self.assertIn("penwidth", source)
        self.assertIn("#1976d2", source)
        self.assertIn("#c62828", source)
        self.assertIn("bias +0.31", source)

    def test_output_path_validation_and_svg_rendering(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            default = resolve_output_path(SAMPLE, None)
            self.assertEqual(default.name, "blue_network.svg")
            with self.assertRaises(ValueError):
                resolve_output_path(SAMPLE, directory / "brain.jpg")
            svg = render_graph(build_graph(self.genome), directory / "brain.svg")
            self.assertEqual(svg, directory / "brain.svg")
            self.assertIn("<svg", svg.read_text())

            dot = render_graph(build_graph(self.genome), directory / "brain.dot")
            self.assertIn("digraph", dot.read_text())
