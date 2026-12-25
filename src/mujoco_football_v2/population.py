"""Population selection and reproduction for controller creatures."""
from __future__ import annotations

import random

import numpy as np

from creature import Creature
from genome import Genome


class Population:
    """A collection of creatures, intentionally shaped like ``wk4_end``."""

    def __init__(self, pop_size: int, gene_count: int = 8):
        self.creatures = [Creature(gene_count) for _ in range(pop_size)]

    @classmethod
    def from_seed(cls, pop_size: int, seed: Genome, mutation_rate: float,
                  max_neurons: int, add_rate=None, remove_rate=None) -> "Population":
        population = cls.__new__(cls)
        population.creatures = [Creature(dna=seed)]
        for _ in range(pop_size - 1):
            dna = seed.mutate(mutation_rate, max_neurons, add_rate, remove_rate)
            population.creatures.append(Creature(dna=dna))
        return population

    @staticmethod
    def get_fitness_map(fitnesses) -> list[float]:
        """Return cumulative roulette-wheel intervals, as in ``wk4_end``."""
        return list(np.cumsum([max(0.0, float(value)) for value in fitnesses]))

    @staticmethod
    def select_parent(fitness_map: list[float]) -> int:
        """Choose one fitness-proportionate index from a cumulative map."""
        if not fitness_map:
            raise ValueError("Cannot select from an empty population")
        if fitness_map[-1] <= 0:
            return random.randrange(len(fitness_map))
        threshold = random.random() * fitness_map[-1]
        for index, upper in enumerate(fitness_map):
            if threshold <= upper:
                return index
        return len(fitness_map) - 1

    def sort(self) -> list[Creature]:
        self.creatures.sort(key=lambda creature: creature.fitness, reverse=True)
        return self.creatures

    def next_generation(self, survival_ratio: float = .2, mutation_rate: float = .1,
                        crossover_ratio: float = .5, recombination_mutation_scale: float = .5,
                        max_neurons: int = 32, node_add_rate=None,
                        node_remove_rate=None, elite: Genome | None = None) -> None:
        """Create children using survivor roulette, crossover, and mutation."""
        ranked = self.sort()
        survivor_count = round(len(ranked) * survival_ratio)
        survivors = ranked[:survivor_count]
        # With --no-elitism no creature is copied unchanged, but every ranked
        # creature remains eligible as a roulette parent.
        parent_pool = survivors or ranked
        children = [creature.copy() for creature in survivors]
        fitness_map = self.get_fitness_map([creature.fitness for creature in parent_pool])

        def mutate(dna: Genome, rate: float) -> Genome:
            """Keep the three familiar mutation stages visible to students."""
            mutated = Genome.point_mutate(dna, rate)
            add_rate = rate if node_add_rate is None else node_add_rate
            remove_rate = rate * .5 if node_remove_rate is None else node_remove_rate
            mutated = Genome.grow_mutate(mutated, add_rate, max_neurons)
            return Genome.shrink_mutate(mutated, remove_rate)

        while len(children) < len(ranked):
            first = parent_pool[self.select_parent(fitness_map)]
            if random.random() < crossover_ratio:
                second = parent_pool[self.select_parent(fitness_map)]
                dna = Genome.crossover(first.dna, second.dna)
                dna = mutate(dna, mutation_rate * recombination_mutation_scale)
            else:
                dna = mutate(first.dna, mutation_rate)
            children.append(Creature(dna=dna))

        if elite is not None:
            children[0] = Creature(dna=elite)
        self.creatures = children[:len(ranked)]
