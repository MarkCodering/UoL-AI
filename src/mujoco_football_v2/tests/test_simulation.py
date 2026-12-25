import random
import unittest

import mujoco
import numpy as np

from creature import Creature, INPUT_NAMES
from metrics import CoevolutionContext
from simulation import Simulation, ThreadedSim, TrialLayout


class SimulationTests(unittest.TestCase):
    def setUp(self):
        self.simulation = Simulation(settle_seconds=0.0)
        self.context = CoevolutionContext(0, 1, "blue", 0, 2, -1, 0, 100)

    def test_scene_inputs_outputs_and_ball_drop(self):
        self.assertEqual(self.simulation.model.nu, 4)
        self.simulation.reset()
        self.assertEqual(self.simulation.inputs("blue").shape, (len(INPUT_NAMES),))
        self.assertGreater(self.simulation.inputs("blue")[3], 0.0)
        self.assertTrue(np.allclose(self.simulation.data.xpos[self.simulation.ball_id], (0.0, 0.0, .55)))
        self.simulation.apply_outputs("blue", (-1.0, 1.0))
        self.simulation.apply_outputs("red", (1.0, -1.0))
        self.assertTrue(np.allclose(self.simulation.data.ctrl, (-20.0, 20.0, 20.0, -20.0)))

    def test_goal_rule_and_finite_match(self):
        self.simulation.reset()
        address = int(self.simulation.ball_joint.qposadr[0])
        self.simulation.data.qpos[address:address + 3] = (1.34, 0.0, .05)
        mujoco.mj_forward(self.simulation.model, self.simulation.data)
        self.assertEqual(self.simulation.scored_by(), "blue")
        random.seed(3)
        report = self.simulation.run_match(Creature(2).dna, Creature(2).dna, self.context, TrialLayout(.03))
        self.assertTrue(np.isfinite(report.maximum_ball_speed))

    def test_oval_barrier_returns_ball_to_play(self):
        self.simulation.reset()
        qpos = int(self.simulation.ball_joint.qposadr[0])
        qvel = int(self.simulation.ball_joint.dofadr[0])
        self.simulation.data.qpos[qpos:qpos + 3] = (0.0, 0.0, .05)
        self.simulation.data.qvel[qvel:qvel + 6] = 0.0
        self.simulation.data.qvel[qvel + 1] = 3.0
        mujoco.mj_forward(self.simulation.model, self.simulation.data)
        maximum_y = 0.0
        for _ in range(1000):
            mujoco.mj_step(self.simulation.model, self.simulation.data)
            maximum_y = max(maximum_y, float(self.simulation.data.xpos[self.simulation.ball_id, 1]))
        self.assertGreater(maximum_y, .8)
        self.assertLess(maximum_y, 1.0)

    def test_ball_has_moderate_rebound(self):
        self.simulation.reset(TrialLayout(2.0))
        heights = []
        for _ in range(500):
            mujoco.mj_step(self.simulation.model, self.simulation.data)
            heights.append(float(self.simulation.data.xpos[self.simulation.ball_id, 2]))
        impact = next(index for index, height in enumerate(heights) if height < .052)
        rebound = max(heights[impact:])
        self.assertGreater(rebound, .12)
        self.assertLess(rebound, .17)

    def test_worker_and_local_evaluation_agree_on_shape(self):
        from population import Population
        population = Population(2, 2)
        parallel_population = Population(2, 2)
        parallel_population.creatures = [creature.copy() for creature in population.creatures]
        opponent = Creature(2).dna
        layouts = [TrialLayout(.02)]
        contexts = [self.context, self.context]
        with ThreadedSim(1, {"settle_seconds": 0.0}) as evaluator:
            result = evaluator.eval_population("blue", population, opponent, contexts, layouts)
        with ThreadedSim(2, {"settle_seconds": 0.0}) as evaluator:
            parallel_result = evaluator.eval_population("blue", parallel_population, opponent, contexts, layouts)
        self.assertEqual(len(population.creatures), 2)
        self.assertGreater(result["physics_steps"], 0)
        self.assertGreater(parallel_result["physics_steps"], 0)
        self.assertTrue(np.allclose(
            [creature.fitness for creature in population.creatures],
            [creature.fitness for creature in parallel_population.creatures],
        ))
