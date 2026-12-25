import random
import unittest
from unittest.mock import patch

import numpy as np

from creature import INPUT_NAMES, OUTPUT_NAMES
from genome import EdgeGene, Genome, NeuronGene, OutputGene
from network import RecurrentNetwork


class GenomeTests(unittest.TestCase):
    def test_graph_mutations_copy_and_validate(self):
        random.seed(4)
        parent = Genome.random(INPUT_NAMES, OUTPUT_NAMES, 4)
        before = parent.to_dict()
        child = Genome.point_mutate(parent, 1.0)
        child = Genome.grow_mutate(child, 1.0, 8)
        child = Genome.shrink_mutate(child, 1.0)
        child.validate(INPUT_NAMES, OUTPUT_NAMES)
        self.assertEqual(parent.to_dict(), before)
        self.assertGreaterEqual(len(child.neurons), 1)

    def test_crossover_and_json_round_trip(self):
        first = Genome.random(INPUT_NAMES, OUTPUT_NAMES, 3)
        second = Genome.random(INPUT_NAMES, OUTPUT_NAMES, 5)
        child = Genome.crossover(first, second)
        child.validate(INPUT_NAMES, OUTPUT_NAMES)
        self.assertEqual(Genome.from_dict(child.to_dict()).to_dict(), child.to_dict())

    def test_growth_clones_an_active_stateful_neuron_without_changing_outputs(self):
        """Growth is expressed immediately but starts as a neutral duplicate."""
        parent = Genome(
            list(INPUT_NAMES), list(OUTPUT_NAMES),
            [
                NeuronGene("integrate", [EdgeGene("input", 0, .5)]),
                NeuronGene("sum", [
                    EdgeGene("input", 1, .25), EdgeGene("constant", 0, 1.0, .1),
                    EdgeGene("input", 2, -.25),
                ]),
            ],
            [OutputGene(0, 1.25, -.1), OutputGene(1, -.75, .2)],
        ).validate(INPUT_NAMES, OUTPUT_NAMES)
        before = parent.to_dict()

        # Select the first motor, which is driven by the stateful integrator.
        with patch("genome.random.random", return_value=0.0), \
             patch("genome.random.randrange", return_value=0):
            child = Genome.grow_mutate(parent, rate=1.0, max_neurons=8)

        new_index = len(parent.neurons)
        self.assertEqual(parent.to_dict(), before)
        self.assertEqual(len(child.neurons), len(parent.neurons) + 1)
        self.assertEqual(child.neurons[new_index].to_dict(), parent.neurons[0].to_dict())
        self.assertEqual(child.outputs[0].neuron, new_index)
        self.assertIn(new_index, [output.neuron for output in child.outputs])
        child.validate(INPUT_NAMES, OUTPUT_NAMES)

        parent_network = RecurrentNetwork(parent)
        child_network = RecurrentNetwork(child)
        for first, second in ((.2, -.1), (-.4, .3), (.5, .2), (0.0, -.2)):
            inputs = np.zeros(len(INPUT_NAMES))
            inputs[:2] = (first, second)
            np.testing.assert_allclose(
                child_network.step(inputs, dt=.1),
                parent_network.step(inputs, dt=.1),
                atol=1e-12,
            )

    def test_growth_respects_rate_and_maximum(self):
        parent = Genome.random(INPUT_NAMES, OUTPUT_NAMES, 2)
        self.assertEqual(
            len(Genome.grow_mutate(parent, rate=0.0, max_neurons=8).neurons),
            len(parent.neurons),
        )
        self.assertEqual(
            len(Genome.grow_mutate(parent, rate=1.0, max_neurons=2).neurons),
            len(parent.neurons),
        )
