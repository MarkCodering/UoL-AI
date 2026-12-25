import unittest

import numpy as np

from creature import Creature, INPUT_NAMES
from genome import Genome


class CreatureTests(unittest.TestCase):
    def test_update_dna_resets_controller_state(self):
        creature = Creature(3)
        first = creature.get_output(np.zeros(len(INPUT_NAMES)), .1)
        creature.update_dna(Genome.random(creature.dna.input_names, creature.dna.output_names, 2))
        second = creature.get_output(np.zeros(len(INPUT_NAMES)), .1)
        self.assertEqual(first.shape, (2,))
        self.assertTrue(np.all(np.isfinite(second)))
        self.assertEqual(creature.fitness, 0.0)
