import unittest

from fitness import calculate_fitness
from metrics import CoevolutionContext
from creature import Creature
from simulation import Simulation, TrialLayout


class CoevolutionTests(unittest.TestCase):
    def test_fitness_and_reports_are_finite(self):
        simulation = Simulation(settle_seconds=0.0)
        context = CoevolutionContext(0, 1, "blue", 0, 1, -1, 0, 1)
        scores, reports = simulation.evaluate_pair(
            Creature(2).dna, Creature(2).dna, context, [TrialLayout(.02)], retain_traces=True
        )
        self.assertIn("blue", scores)
        self.assertTrue(reports[0].trace)
        self.assertGreaterEqual(calculate_fitness(reports[0], "blue"), 0.0)
