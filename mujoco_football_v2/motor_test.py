"""View the recurrent-controller equivalent of the old Motor example.

The original worksheet asked each waveform Motor for a velocity. Here each
Creature receives sensor inputs and its recurrent brain supplies the two wheel
velocities. The fixed football body remains in the MJCF scene.
"""
from __future__ import annotations

import time

import mujoco
import mujoco.viewer

from creature import Creature
from simulation import ROLES, Simulation, TrialLayout


def main() -> None:
    simulation = Simulation()
    creatures = {"blue": Creature(8), "red": Creature(8)}
    simulation.reset(TrialLayout())
    viewer = mujoco.viewer.launch_passive(simulation.model, simulation.data)
    try:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = simulation.ball_id
            viewer.cam.distance = 3.3
        while viewer.is_running():
            with viewer.lock():
                for role in ROLES:
                    outputs = creatures[role].get_output(
                        simulation.inputs(role),
                        simulation.interval_steps * simulation.model.opt.timestep,
                    )
                    simulation.apply_outputs(role, outputs)
                for _ in range(simulation.interval_steps):
                    mujoco.mj_step(simulation.model, simulation.data)
            viewer.sync()
            time.sleep(1 / simulation.control_hz)
    finally:
        viewer.close()


if __name__ == "__main__":
    main()
