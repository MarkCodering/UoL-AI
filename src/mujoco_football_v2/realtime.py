"""Replay saved blue/red champion pairs in the symmetric football scene."""
from __future__ import annotations

import argparse
from collections import deque
import json
from pathlib import Path
import time

import glfw
import mujoco
import mujoco.viewer
import numpy as np

from genome import Genome
from metrics import CoevolutionContext
from network import RecurrentNetwork
from simulation import ROLES, Simulation, TrialLayout


class Commands:
    """Collect viewer key presses without changing MuJoCo's callback thread."""

    def __init__(self):
        self.items = deque()

    def callback(self, key):
        self.items.append(key)

    def consume(self):
        reset = pause = close = False
        cycle_delta = layout_delta = None
        while self.items:
            key = self.items.popleft()
            if key == glfw.KEY_UP:
                cycle_delta = 1
            elif key == glfw.KEY_DOWN:
                cycle_delta = -1
            elif key == glfw.KEY_RIGHT:
                layout_delta = 1
            elif key == glfw.KEY_LEFT:
                layout_delta = -1
            elif key == glfw.KEY_F8:
                reset = True
            elif key in (glfw.KEY_SPACE, glfw.KEY_F9):
                pause = not pause
            elif key == glfw.KEY_F10:
                close = True
        return reset, pause, close, cycle_delta, layout_delta


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--cycle", default="latest", help="cycle number or latest")
    parser.add_argument("--trial-index", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--pause-on-goal", action="store_true")
    parser.add_argument("--headless", action="store_true")
    return parser


def champion_folders(run: Path) -> list[Path]:
    return sorted((run / "champions").glob("cycle_*"))


def load_pair(folder: Path):
    scores = json.loads((folder / "match_report.json").read_text()).get("scores", {})
    return Genome.load(folder / "blue.json"), Genome.load(folder / "red.json"), scores


def main() -> None:
    args = build_parser().parse_args()
    run = args.run.resolve()
    config = json.loads((run / "config.json").read_text())
    saved_scene = Path(config["mjcf"]).expanduser()
    if not saved_scene.is_file():
        saved_scene = Path(__file__).with_name("scene.xml")
        print(f"Saved scene is unavailable; using {saved_scene}.", flush=True)
    settings = {
        key: value for key, value in config.items()
        if key in ("settle_seconds", "control_hz", "position_scale", "velocity_scale", "wheel_speed_scale", "max_velocity", "pitch_limit", "stop_on_goal")
    }
    settings["mjcf"] = str(saved_scene)
    simulation = Simulation(**settings)
    layouts = [TrialLayout(**item) for item in config["trial_layouts"]]
    folders = champion_folders(run)
    if not folders:
        raise FileNotFoundError(f"No saved champion cycles in {run}")
    cycle_index = len(folders) - 1 if args.cycle == "latest" else next(
        index for index, folder in enumerate(folders)
        if folder.name == f"cycle_{int(args.cycle):04d}"
    )
    layout_index = args.trial_index
    blue, red, scores = load_pair(folders[cycle_index])

    def current_layout():
        return layouts[layout_index % len(layouts)]

    def context():
        return CoevolutionContext(cycle_index, len(folders), "replay", 0, 1, cycle_index, 0, 0)

    if args.headless:
        values, reports = simulation.evaluate_pair(blue, red, context(), layouts, retain_traces=False)
        print(f"cycle={folders[cycle_index].name} scores={values} scorer={reports[0].scoring_player}")
        return

    commands = Commands()
    paused = False
    networks = {}
    step = 0
    scorer = None
    wall_origin = time.perf_counter()

    def reset():
        nonlocal networks, step, scorer, wall_origin
        simulation.reset(current_layout())
        networks = {role: RecurrentNetwork(genome) for role, genome in (("blue", blue), ("red", red))}
        step = 0
        scorer = None
        wall_origin = time.perf_counter()

    reset()
    viewer = mujoco.viewer.launch_passive(simulation.model, simulation.data, key_callback=commands.callback)
    try:
        with viewer.lock():
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = simulation.ball_id
            viewer.cam.distance = 3.3
        print("Controls: Up/Down cycle, Left/Right ball drop, Space pause/play, F8 reset, F10 quit; mouse rotates and zooms.")
        started = time.monotonic()
        render_period = 1 / 60
        while viewer.is_running() and time.monotonic() - started < args.seconds:
            do_reset, toggle_pause, close, cycle_delta, layout_delta = commands.consume()
            if close:
                break
            if cycle_delta is not None:
                cycle_index = (cycle_index + cycle_delta) % len(folders)
                blue, red, scores = load_pair(folders[cycle_index])
                do_reset = True
            if layout_delta is not None:
                layout_index += layout_delta
                do_reset = True
            if do_reset:
                reset()
            if toggle_pause:
                paused = not paused
                wall_origin = time.perf_counter() - step * simulation.model.opt.timestep

            with viewer.lock():
                if not paused:
                    target = int((time.perf_counter() - wall_origin) / simulation.model.opt.timestep)
                    while step < target:
                        if step % simulation.interval_steps == 0:
                            for role in ROLES:
                                outputs = networks[role].step(simulation.inputs(role), simulation.interval_steps * simulation.model.opt.timestep)
                                simulation.apply_outputs(role, outputs)
                        mujoco.mj_step(simulation.model, simulation.data)
                        step += 1
                        scorer = simulation.scored_by() or scorer
                        if scorer and args.pause_on_goal:
                            paused = True
                            break
                ball = simulation.data.xpos[simulation.ball_id]
                distances = {
                    role: float(np.linalg.norm((ball - simulation.goal_positions[role])[:2]))
                    for role in ROLES
                }
                hud = (
                    f"{folders[cycle_index].name}  fitness blue={scores.get('blue', 0):.3f} red={scores.get('red', 0):.3f}\n"
                    f"drop={layout_index % len(layouts) + 1}/{len(layouts)}  time={step * simulation.model.opt.timestep:.1f}s  paused={paused}  scorer={scorer or '-'}\n"
                    f"ball-to-blue-goal={distances['blue']:.3f}  ball-to-red-goal={distances['red']:.3f}"
                )
            viewer.set_texts((None, None, "Co-evolved two-goal football", hud))
            viewer.sync()
            time.sleep(render_period)
    finally:
        viewer.close()
        time.sleep(.1)


if __name__ == "__main__":
    main()
