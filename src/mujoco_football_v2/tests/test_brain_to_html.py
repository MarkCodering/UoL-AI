import tempfile
import unittest
from pathlib import Path

from brain_to_html import build_network, resolve_output_path
from genome import Genome


HERE = Path(__file__).resolve().parents[1]
SAMPLE = HERE / "evolution-output/20261106-153227/champions/cycle_0044/blue.json"


class InteractiveGenomeVisualisationTests(unittest.TestCase):
    def setUp(self):
        self.genome = Genome.load(SAMPLE)

    def test_network_contains_inputs_neurons_outputs_and_styled_edges(self):
        network = build_network(self.genome, SAMPLE.name)
        node_ids = {node["id"] for node in network.nodes}
        self.assertTrue({f"input_{index}" for index in range(18)} <= node_ids)
        self.assertTrue({f"neuron_{index}" for index in range(11)} <= node_ids)
        self.assertTrue({"output_0", "output_1"} <= node_ids)
        self.assertTrue(any(node["id"].startswith("constant_") for node in network.nodes))
        self.assertTrue(any(edge.get("dashes") for edge in network.edges))
        self.assertTrue(any(edge["color"]["color"] == "#1976d2" for edge in network.edges))
        self.assertTrue(any(edge["color"]["color"] == "#c62828" for edge in network.edges))
        unused = next(node for node in network.nodes if node["id"] == "input_2")
        self.assertEqual(unused["font"]["color"], "#90a4ae")
        self.assertEqual(unused["fixed"], {"x": True, "y": True})

    def test_html_output_and_path_validation(self):
        self.assertEqual(resolve_output_path(SAMPLE, None).name, "blue_network.html")
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "brain.html"
            build_network(self.genome).write_html(str(output), open_browser=False)
            contents = output.read_text()
            self.assertIn("vis-network", contents)
            self.assertIn("ball_local_x", contents)
            self.assertIn('"dragNodes": false', contents)
        with self.assertRaises(ValueError):
            resolve_output_path(SAMPLE, Path("brain.svg"))
