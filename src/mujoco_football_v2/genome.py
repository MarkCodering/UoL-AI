"""The graph-based DNA for one football controller.

Unlike the earlier ``wk4_end`` creature genome, this DNA does not change the
robot's body.  The MuJoCo scene contains two fixed football robots.  A genome
develops into the recurrent neural controller used by one of those robots.
"""
from __future__ import annotations

import copy
import json
import random
from dataclasses import dataclass, field


FORMAT = "mujoco-football-brain"
VERSION = 1

# A function's input count is part of its genotype. It lets structural
# mutation rewire a graph without needing a hand-designed network.
FUNCTION_INPUTS = {
    "sum": 3, "product": 3, "divide": 2, "threshold": 3,
    "greater_than": 2, "sign": 1, "minimum": 3, "maximum": 3,
    "absolute": 1, "if": 3, "sine": 1, "cosine": 1, "atan": 1,
    "sigmoid": 1, "integrate": 1, "differentiate": 1, "smooth": 2,
    "memory": 2, "oscillate_wave": 2, "oscillate_saw": 2,
}


def clamp(value: float, low: float, high: float) -> float:
    """Keep an evolvable numeric parameter in a safe range."""
    return min(max(value, low), high)


@dataclass
class EdgeGene:
    """One incoming connection from a sensor, neuron, or constant."""

    source: str = "input"
    index: int = 0
    weight: float = 1.0
    value: float = 0.0

    @classmethod
    def random(cls, input_count: int, neuron_count: int) -> "EdgeGene":
        source = random.choices(("input", "neuron", "constant"), (4, 5, 1))[0]
        upper = input_count if source == "input" else neuron_count
        return cls(source, random.randrange(max(1, upper)), random.uniform(-2, 2), random.uniform(-1, 1))

    def point_mutate(self, rate: float, input_count: int, neuron_count: int) -> None:
        if random.random() < rate:
            self.source = random.choice(("input", "neuron", "constant"))
        if random.random() < rate:
            upper = input_count if self.source == "input" else neuron_count
            self.index = random.randrange(max(1, upper))
        if random.random() < rate:
            self.weight = clamp(self.weight + random.gauss(0, .3), -5, 5)
        if random.random() < rate:
            self.value = clamp(self.value + random.gauss(0, .2), -2, 2)

    def to_dict(self) -> dict:
        return vars(self).copy()

    @classmethod
    def from_dict(cls, data: dict) -> "EdgeGene":
        return cls(**data)


@dataclass
class NeuronGene:
    """A neuron operation and the graph edges supplying its values."""

    function: str = "sum"
    inputs: list[EdgeGene] = field(default_factory=list)

    def fix_input_count(self, input_count: int, neuron_count: int) -> None:
        required = FUNCTION_INPUTS[self.function]
        while len(self.inputs) < required:
            self.inputs.append(EdgeGene.random(input_count, neuron_count))
        self.inputs = self.inputs[:required]

    @classmethod
    def random(cls, input_count: int, neuron_count: int) -> "NeuronGene":
        neuron = cls(random.choice(tuple(FUNCTION_INPUTS)))
        neuron.fix_input_count(input_count, neuron_count)
        return neuron

    def point_mutate(self, rate: float, input_count: int, neuron_count: int) -> None:
        if random.random() < rate:
            self.function = random.choice(tuple(FUNCTION_INPUTS))
        self.fix_input_count(input_count, neuron_count)
        for edge in self.inputs:
            edge.point_mutate(rate, input_count, neuron_count)

    def to_dict(self) -> dict:
        return {"function": self.function, "inputs": [edge.to_dict() for edge in self.inputs]}

    @classmethod
    def from_dict(cls, data: dict) -> "NeuronGene":
        return cls(data["function"], [EdgeGene.from_dict(edge) for edge in data["inputs"]])


@dataclass
class OutputGene:
    """A weighted reference from one neuron to a wheel command."""

    neuron: int = 0
    weight: float = 1.0
    bias: float = 0.0

    @classmethod
    def random(cls, count: int) -> "OutputGene":
        return cls(random.randrange(max(1, count)), random.uniform(-2, 2), random.uniform(-.5, .5))

    def point_mutate(self, rate: float, count: int) -> None:
        if random.random() < rate:
            self.neuron = random.randrange(max(1, count))
        if random.random() < rate:
            self.weight = clamp(self.weight + random.gauss(0, .3), -5, 5)
        if random.random() < rate:
            self.bias = clamp(self.bias + random.gauss(0, .2), -2, 2)

    def to_dict(self) -> dict:
        return vars(self).copy()

    @classmethod
    def from_dict(cls, data: dict) -> "OutputGene":
        return cls(**data)


@dataclass
class Genome:
    """Variable-size recurrent-controller genome with named I/O channels."""

    input_names: list[str]
    output_names: list[str]
    neurons: list[NeuronGene]
    outputs: list[OutputGene]

    @classmethod
    def random(cls, input_names, output_names, gene_count: int = 8) -> "Genome":
        count = max(1, int(gene_count))
        return cls(
            list(input_names), list(output_names),
            [NeuronGene.random(len(input_names), count) for _ in range(count)],
            [OutputGene.random(count) for _ in output_names],
        )

    # Mirrors wk4_end, but returns one graph genome instead of morphology rows.
    get_random_genome = random

    def copy(self) -> "Genome":
        return copy.deepcopy(self)

    def upgrade_interface(self, input_names, output_names) -> "Genome":
        """Load older 15-input football DNA by appending opponent inputs."""
        target_inputs, target_outputs = list(input_names), list(output_names)
        if self.output_names != target_outputs:
            raise ValueError("Genome outputs do not match football wheel interface")
        if self.input_names == target_inputs:
            return self.copy().validate(target_inputs, target_outputs)
        if self.input_names == target_inputs[:15] and len(target_inputs) == 18:
            child = self.copy()
            child.input_names = target_inputs
            return child.validate(target_inputs, target_outputs)
        raise ValueError("Genome inputs do not match this football interface")

    def validate(self, input_names=None, output_names=None) -> "Genome":
        if not self.neurons:
            raise ValueError("A controller needs at least one neuron")
        if input_names is not None and list(input_names) != self.input_names:
            raise ValueError("Genome inputs do not match football interface")
        if output_names is not None and list(output_names) != self.output_names:
            raise ValueError("Genome outputs do not match football interface")
        if len(self.outputs) != len(self.output_names):
            raise ValueError("Output genes do not match output names")

        count = len(self.neurons)
        for neuron in self.neurons:
            if neuron.function not in FUNCTION_INPUTS:
                raise ValueError("Unknown neuron function")
            if len(neuron.inputs) != FUNCTION_INPUTS[neuron.function]:
                raise ValueError("Neuron has the wrong number of inputs")
            for edge in neuron.inputs:
                if edge.source not in ("input", "neuron", "constant"):
                    raise ValueError("Invalid edge source")
                if edge.source == "constant":
                    continue
                limit = len(self.input_names) if edge.source == "input" else count
                if not 0 <= edge.index < limit:
                    raise ValueError("Invalid edge index")
        if any(not 0 <= output.neuron < count for output in self.outputs):
            raise ValueError("Invalid output neuron")
        return self

    def _repair(self) -> "Genome":
        """Repair graph indices after crossover or structural mutation."""
        count = len(self.neurons)
        for neuron in self.neurons:
            for edge in neuron.inputs:
                if edge.source == "input":
                    edge.index %= len(self.input_names)
                elif edge.source == "neuron":
                    edge.index %= count
        for output in self.outputs:
            output.neuron %= count
        return self.validate()

    @staticmethod
    def crossover(first: "Genome", second: "Genome") -> "Genome":
        """Make a valid child by mixing aligned graph genes from two parents."""
        first.validate()
        second.validate()
        if first.input_names != second.input_names or first.output_names != second.output_names:
            raise ValueError("Incompatible controller interfaces")
        count = random.choice((len(first.neurons), len(second.neurons)))
        neurons = []
        for index in range(count):
            choices = [parent.neurons[index] for parent in (first, second) if index < len(parent.neurons)]
            neurons.append(copy.deepcopy(random.choice(choices)))
        outputs = [copy.deepcopy(random.choice(pair)) for pair in zip(first.outputs, second.outputs)]
        return Genome(list(first.input_names), list(first.output_names), neurons, outputs)._repair()

    @staticmethod
    def point_mutate(dna: "Genome", rate: float = .1) -> "Genome":
        """Mutate operations, graph edges, weights, and output genes only."""
        child = dna.copy()
        for neuron in child.neurons:
            neuron.point_mutate(rate, len(child.input_names), len(child.neurons))
        for output in child.outputs:
            output.point_mutate(rate, len(child.neurons))
        return child._repair()

    @staticmethod
    def grow_mutate(dna: "Genome", rate: float = .1, max_neurons: int = 32) -> "Genome":
        """Possibly clone an output-driving neuron and redirect one motor.

        A wholly random new neuron is usually disconnected, so selection has
        no opportunity to preserve it while later mutations try to wire it in.
        Instead, this operation duplicates a neuron that already controls a
        motor.  The clone starts on a live sensor-to-motor path and produces
        the same output as its source until later mutations diversify it.
        """
        child = dna.copy()
        if len(child.neurons) < max_neurons and random.random() < rate:
            output = child.outputs[random.randrange(len(child.outputs))]
            source_neuron = output.neuron
            child.neurons.append(copy.deepcopy(child.neurons[source_neuron]))
            # Keep the motor's evolved scale and bias.  Only its source is
            # redirected, so this is behaviour-preserving at the moment of
            # growth, including for stateful functions with reset state.
            output.neuron = len(child.neurons) - 1
        return child._repair()

    @staticmethod
    def shrink_mutate(dna: "Genome", rate: float = .05) -> "Genome":
        """Possibly remove one neuron, then repair recurrent references."""
        child = dna.copy()
        if len(child.neurons) > 1 and random.random() < rate:
            del child.neurons[random.randrange(len(child.neurons))]
        return child._repair()

    def mutate(self, rate: float = .1, max_neurons: int = 32,
               node_add_rate: float | None = None,
               node_remove_rate: float | None = None) -> "Genome":
        """Convenience mutation used by population evolution."""
        add_rate = rate if node_add_rate is None else node_add_rate
        remove_rate = rate * .5 if node_remove_rate is None else node_remove_rate
        child = Genome.point_mutate(self, rate)
        child = Genome.grow_mutate(child, add_rate, max_neurons)
        return Genome.shrink_mutate(child, remove_rate)

    def to_dict(self) -> dict:
        return {
            "format": FORMAT, "version": VERSION,
            "input_count": len(self.input_names), "output_count": len(self.output_names),
            "input_names": self.input_names, "output_names": self.output_names,
            "neurons": [neuron.to_dict() for neuron in self.neurons],
            "outputs": [output.to_dict() for output in self.outputs],
        }

    def save(self, path) -> None:
        path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, data: dict) -> "Genome":
        if data.get("format") != FORMAT or data.get("version") != VERSION:
            raise ValueError("Expected a version-1 mujoco-football-brain genome")
        genome = cls(
            list(data["input_names"]), list(data["output_names"]),
            [NeuronGene.from_dict(neuron) for neuron in data["neurons"]],
            [OutputGene.from_dict(output) for output in data["outputs"]],
        )
        if data.get("input_count") != len(genome.input_names):
            raise ValueError("Genome input count does not match names")
        if data.get("output_count") != len(genome.output_names):
            raise ValueError("Genome output count does not match names")
        return genome.validate()

    @classmethod
    def load(cls, path) -> "Genome":
        return cls.from_dict(json.loads(path.read_text()))
