# From `wk4_end` Creatures to Co-Evolved Football

The pipeline is deliberately familiar:

| `wk4_end` | Two-goal football |
| --- | --- |
| Flat DNA rows | `Genome`: a directed recurrent graph |
| `Creature.dna` | `Creature.dna` |
| Expanded links / URDF | Fixed robot body in `scene.xml` |
| `Motor.get_output()` | `Creature.get_output(inputs, dt)` |
| PyBullet stepping | MuJoCo `MjModel`, `MjData`, and `mj_step` |
| One population | Blue and red populations evolving alternately |
| Distance travelled | Role-relative football fitness |
| CSV elite | Versioned JSON champion pair |

## What still evolves?

The older worksheet evolved both morphology and simple motor waveforms. This
project holds morphology fixed so that students can focus on recurrent neural
controllers and co-evolution. A genome contains neuron functions, weighted
input/recurrent edges, and two output genes for the drive wheels.

`Creature` remains the object that joins DNA, a developed phenotype, fitness,
and reports. It does *not* contain a MuJoCo body: blue and red share the fixed
physical bodies declared in MJCF (equivalent to URDF) in the file scene.xml. In fact, 

## Familiar GA operations

The operations map directly, though graph mutation has richer effects:

```python
child = Genome.crossover(parent_a.dna, parent_b.dna)
child = Genome.point_mutate(child, rate=.1)
child = Genome.grow_mutate(child, rate=.1, max_neurons=32)
child = Genome.shrink_mutate(child, rate=.05)
```

`Population.next_generation()` performs the same sequence, retaining the top
survivors and selecting parents with a cumulative fitness map. Unlike a single
fitness landscape, blue is always assessed against red's current champion and
vice versa.

## Simulation loop

The old `run_creature()` becomes `Simulation.run_match(blue, red, context,
layout)`. Every controller update reads the 18 sensors, advances its own
recurrent state, and maps two outputs onto its own wheel actuators. The match
report then goes to `fitness.calculate_fitness(report, role)`.

Start with `starter.py`, inspect `motor_test.py`, then modify `fitness.py` and
run a small population before attempting longer co-evolution experiments.
