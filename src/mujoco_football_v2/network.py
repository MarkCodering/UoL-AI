"""Developed synchronous recurrent controller phenotype."""
from __future__ import annotations

import math

import numpy as np


class RecurrentNetwork:
    """Evaluate one graph genome while keeping its recurrent state separate."""

    def __init__(self, genome):
        self.genome = genome.validate()
        self.reset()

    def reset(self) -> None:
        """Clear outputs and stateful-function memory before a new trial."""
        self.outputs = np.zeros(len(self.genome.neurons))
        self.states = np.zeros_like(self.outputs)
        self.previous = np.zeros_like(self.outputs)

    def _edge_value(self, edge, external, previous_outputs) -> float:
        if edge.source == "constant":
            source_value = edge.value
        elif edge.source == "input":
            source_value = external[edge.index]
        else:
            # Recurrent edges always read the *previous* synchronous update.
            source_value = previous_outputs[edge.index]
        return float(source_value * edge.weight)

    def _function(self, name, values, index, dt) -> float:
        values = list(values)
        padded = values + [0.0, 0.0, 0.0]
        state = self.states[index]
        if name == "sum":
            # Stateless: add all incoming values together.
            value = sum(values)
        elif name == "product":
            # Stateless: multiply all incoming values together.
            value = math.prod(values)
        elif name == "divide":
            # Stateless: divide the first value by the second; avoid division by zero.
            value = padded[0] / padded[1] if abs(padded[1]) > 1e-6 else 0.0
        elif name == "threshold":
            # Stateless: emit +1 when earlier inputs exceed the final threshold input.
            value = 1.0 if sum(values[:-1]) > values[-1] else -1.0
        elif name == "greater_than":
            # Stateless: compare two values and emit a binary +1 or -1 result.
            value = 1.0 if padded[0] > padded[1] else -1.0
        elif name == "sign":
            # Stateless: report whether one value is non-negative (+1) or negative (-1).
            value = 1.0 if padded[0] >= 0 else -1.0
        elif name == "minimum":
            # Stateless: select the smallest incoming value.
            value = min(values)
        elif name == "maximum":
            # Stateless: select the largest incoming value.
            value = max(values)
        elif name == "absolute":
            # Stateless: remove the sign from one value.
            value = abs(padded[0])
        elif name == "if":
            # Stateless: choose the second or third value using the first value's sign.
            value = padded[1] if padded[0] > 0 else padded[2]
        elif name == "sine":
            # Stateless: apply a smooth periodic sine non-linearity.
            value = math.sin(padded[0])
        elif name == "cosine":
            # Stateless: apply a smooth periodic cosine non-linearity.
            value = math.cos(padded[0])
        elif name == "atan":
            # Stateless: compress one unbounded value smoothly into a limited range.
            value = math.atan(padded[0])
        elif name == "sigmoid":
            # Stateless: squash one value smoothly into approximately [-1, 1].
            value = 2 / (1 + math.exp(-np.clip(padded[0], -20, 20))) - 1
        elif name == "integrate":
            # Stateful: accumulate one input over time as a ramp or clock signal.
            self.states[index] = state + padded[0] * dt
            value = self.states[index]
        elif name == "differentiate":
            # Stateful: measure how quickly one input changed since the last update.
            value = (padded[0] - self.previous[index]) / max(dt, 1e-6)
            self.previous[index] = padded[0]
        elif name == "smooth":
            # Stateful: move stored state towards input zero; input one sets speed.
            self.states[index] = state + np.clip(abs(padded[1]), 0, 1) * (padded[0] - state)
            value = self.states[index]
        elif name == "memory":
            # Stateful: store input zero while input one is positive; otherwise hold it.
            if padded[1] > 0:
                self.states[index] = padded[0]
            value = self.states[index]
        else:
            # Stateful: both oscillators advance an internal phase; input zero
            # controls frequency and input one offsets that phase.
            self.states[index] = (state + abs(padded[0]) * dt * 2 * math.pi) % (2 * math.pi)
            phase = self.states[index] + padded[1]
            value = math.sin(phase) if name == "oscillate_wave" else phase / math.pi - 1
        return float(np.clip(np.nan_to_num(value), -10.0, 10.0))

    def step(self, external, dt: float = 1 / 30) -> np.ndarray:
        """Perform one synchronous recurrent update and return wheel outputs."""
        external = np.asarray(external, dtype=float)
        if external.shape != (len(self.genome.input_names),):
            raise ValueError("External input size does not match genome")
        old_outputs = self.outputs.copy()
        new_outputs = []
        for index, neuron in enumerate(self.genome.neurons):
            values = [self._edge_value(edge, external, old_outputs) for edge in neuron.inputs]
            new_outputs.append(self._function(neuron.function, values, index, dt))
        self.outputs = np.asarray(new_outputs)
        return np.asarray([
            np.tanh(self.outputs[output.neuron] * output.weight + output.bias)
            for output in self.genome.outputs
        ])
