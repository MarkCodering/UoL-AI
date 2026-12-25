import random
import unittest

from population import Population


class PopulationTests(unittest.TestCase):
    def test_roulette_helpers_and_no_elitism(self):
        random.seed(5)
        population = Population(6, 3)
        for index, creature in enumerate(population.creatures):
            creature.fitness = float(index)
        before = [creature.dna.to_dict() for creature in population.creatures]
        fitness_map = population.get_fitness_map([creature.fitness for creature in population.creatures])
        self.assertLess(population.select_parent(fitness_map), 6)
        population.next_generation(survival_ratio=0.0, mutation_rate=1.0, crossover_ratio=0.0, max_neurons=8)
        self.assertEqual(len(population.creatures), 6)
        self.assertNotEqual([creature.dna.to_dict() for creature in population.creatures], before)

    def test_zero_fitness_fallback(self):
        self.assertIn(Population.select_parent([0.0, 0.0, 0.0]), range(3))
