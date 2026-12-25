# Co-Evolved Two-Goal Football

This is a teaching-oriented MuJoCo follow-on to the PyBullet creatures
worksheet. Two fixed two-wheel robots play symmetric football; evolution
changes their recurrent neural controllers, not their bodies.

```bash
source ~/Python/creatures/bin/activate
cd mujoco-football-coevolution
python -m unittest discover -v
python starter.py
```

## Run evolution

```bash
python run_coevolution.py \
  --cycles 100 --population-size 256 --workers 7 --seed 42 \
  --output-dir evolution-output/two-goal-001
```

Each cycle first evolves blue against the latest red champion, then evolves
red against the newly selected blue champion. Every candidate sees the same
saved ball drops, so their fitnesses are comparable. `history.csv` records
both populations; each `champions/cycle_NNNN/` directory contains `blue.json`,
`red.json`, and a full match report.

Replay the newest pair:

```bash
python realtime.py evolution-output/two-goal-001
```

Use Up/Down for generations, Left/Right for the saved ball drops, Space to
pause, F8 to reset, and F10 to quit. `motor_test.py` is the direct interactive
analogue of the old waveform-motor example.

## Familiar structure

`Genome` is the graph DNA; its neurons and weighted edges develop into a
`RecurrentNetwork`. A `Creature` owns one genome, its transient recurrent
phenotype, fitness, and match reports. `Population.creatures` uses the same
roulette-selection vocabulary as the earlier worksheet, while preserving top
survivors as elitism. `Simulation` runs a match and `ThreadedSim` evaluates a
population with a persistent worker pool.

The key change is co-evolution: a creature's fitness depends on the current
opponent champion. The student-editable [fitness.py](fitness.py) receives a
typed `MatchReport` containing ball, player, contact, control, and trace data.

## Controller interface

Each controller receives 18 normalised inputs: ball position and velocity,
attacking-goal position, robot velocity, yaw rate, wheel speeds, and opponent
position/presence. It emits two values in `[-1, 1]`, mapped to left and right
wheel velocity actuators. The recurrent controller updates at 10 Hz; MuJoCo
physics runs at 500 Hz.

Existing version-1 two-goal genome JSON and champion folders remain replayable.
The older asymmetric striker-versus-goalkeeper task has been removed.

## Visualise a controller genome

Render any saved controller graph with Graphviz.  The diagram shows all named
inputs, the recurrent function graph, constants, signed weights, output biases,
and the two wheel drives.  Dashed neuron-to-neuron edges read the previous
controller timestep.

```bash
pip install graphviz          # Python wrapper; Graphviz's `dot` is also required
python visualise_genome.py \
  evolution-output/20261106-153227/champions/cycle_0044/blue.json \
  --output blue_brain.svg
```

The output suffix selects the format: `.svg`, `.png`, `.pdf`, or `.dot`.
Without `--output`, the tool writes `blue_network.svg` beside the input genome.

For an interactive, draggable browser view that does not require Graphviz or
`dot`, install PyVis and write HTML instead:

```bash
pip install pyvis
python brain_to_html.py \
  evolution-output/20261106-153227/champions/cycle_0044/blue.json \
  --output blue_brain.html
```

Open the resulting file in a browser. Hover nodes and edges for details, drag
nodes to inspect recurrent paths, and use the navigation controls to zoom.
