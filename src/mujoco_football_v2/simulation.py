"""MuJoCo simulation and multiprocessing evaluation for two-goal football."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time

import mujoco
import numpy as np

from creature import Creature, INPUT_NAMES, OUTPUT_NAMES
from fitness import calculate_fitness
from genome import Genome
from metrics import AgentRunMetrics, CoevolutionContext, MatchReport, MatchStepSample
from network import RecurrentNetwork


ROLES = ("blue", "red")


def _tuple(values) -> tuple[float, ...]:
    return tuple(float(value) for value in np.asarray(values).flat)


def _yaw_quaternion(yaw: float) -> tuple[float, float, float, float]:
    return (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))


def _planar_distance(first, second) -> float:
    return float(np.linalg.norm(np.asarray(first)[:2] - np.asarray(second)[:2]))


@dataclass(frozen=True)
class TrialLayout:
    """One common ball release that every creature sees in a generation."""

    duration_seconds: float = 12.0
    ball_angular_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    ball_linear_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class AgentSpec:
    """MuJoCo IDs and starting pose for one fixed robot body."""

    role: str
    body_id: int
    free_joint: int
    left_joint: int
    right_joint: int
    actuator_ids: tuple[int, int]
    start_xy: tuple[float, float]
    start_yaw: float


class Simulation:
    """One compiled symmetric world reused for many creature matches."""

    def __init__(self, mjcf=None, *, settle_seconds=.25, control_hz=10.0,
                 position_scale=2.0, velocity_scale=3.0, wheel_speed_scale=20.0,
                 max_velocity=40.0, pitch_limit=3.0, stop_on_goal=True):
        if mjcf is None:
            mjcf = Path(__file__).with_name("scene.xml")
        self.model = mujoco.MjModel.from_xml_path(str(mjcf))
        self.data = mujoco.MjData(self.model)
        self.settle_seconds = float(settle_seconds)
        self.control_hz = float(control_hz)
        self.position_scale = float(position_scale)
        self.velocity_scale = float(velocity_scale)
        self.wheel_speed_scale = float(wheel_speed_scale)
        self.max_velocity = float(max_velocity)
        self.pitch_limit = float(pitch_limit)
        self.stop_on_goal = bool(stop_on_goal)
        self.interval_steps = max(1, round(1 / (self.control_hz * self.model.opt.timestep)))
        self.settle_steps = max(0, math.ceil(self.settle_seconds / self.model.opt.timestep))

        self.ball_id = self.model.body("football").id
        self.ball_joint = self.model.joint("football_free")
        self.ball_geom = self.model.geom("football_collision").id
        self.agents = {
            "blue": self._agent("blue", (-.92, 0.0), 0.0),
            "red": self._agent("red", (.92, 0.0), math.pi),
        }
        self.geom_masks = {role: self._geometry_mask(spec.body_id) for role, spec in self.agents.items()}
        self.ball_radius = float(self.model.geom_size[self.ball_geom, 0])
        post = self.model.geom("right_left_post")
        self.post_radius = float(self.model.geom_size[post.id, 0])
        self.goal_lines = {
            "blue": float(self.model.geom_pos[post.id, 0]),
            "red": float(self.model.geom_pos[self.model.geom("left_left_post").id, 0]),
        }
        self.goal_half_width = abs(float(self.model.geom_pos[post.id, 1])) - self.post_radius
        crossbar = self.model.geom("right_crossbar")
        self.crossbar_bottom = float(self.model.geom_pos[crossbar.id, 2] - self.model.geom_size[crossbar.id, 0])
        self.goal_positions = {role: np.array((line, 0.0, self.ball_radius)) for role, line in self.goal_lines.items()}
        self._settled_state = None

    @property
    def input_names(self):
        return INPUT_NAMES

    @property
    def output_names(self):
        return OUTPUT_NAMES

    def _agent(self, role: str, start_xy, start_yaw: float) -> AgentSpec:
        return AgentSpec(
            role, self.model.body(role).id, self.model.joint(f"{role}_free").id,
            self.model.joint(f"{role}_left_wheel_hinge").id,
            self.model.joint(f"{role}_right_wheel_hinge").id,
            (self.model.actuator(f"{role}_left_drive").id, self.model.actuator(f"{role}_right_drive").id),
            start_xy, start_yaw,
        )

    def _geometry_mask(self, ancestor: int) -> np.ndarray:
        mask = np.zeros(self.model.ngeom, dtype=bool)
        for geom in range(self.model.ngeom):
            body = int(self.model.geom_bodyid[geom])
            while body:
                if body == ancestor:
                    mask[geom] = True
                    break
                body = int(self.model.body_parentid[body])
        return mask

    def steps_for(self, seconds: float) -> int:
        return max(1, math.ceil(float(seconds) / self.model.opt.timestep))

    def _capture_state(self) -> dict:
        state = {name: getattr(self.data, name).copy() for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart")}
        state["time"] = float(self.data.time)
        return state

    def _restore_state(self, state: dict) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for name in ("qpos", "qvel", "act", "ctrl", "qacc_warmstart"):
            getattr(self.data, name)[:] = state[name]
        self.data.time = state["time"]

    def _set_agent_pose(self, spec: AgentSpec) -> None:
        address = int(self.model.joint(spec.free_joint).qposadr[0])
        self.data.qpos[address:address + 3] = (*spec.start_xy, .078)
        self.data.qpos[address + 3:address + 7] = _yaw_quaternion(spec.start_yaw)

    def _settle_robots(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        for spec in self.agents.values():
            self._set_agent_pose(spec)
        ball_address = int(self.ball_joint.qposadr[0])
        self.data.qpos[ball_address:ball_address + 3] = (0.0, 0.0, -5.0)
        self.data.ctrl[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        for _ in range(self.settle_steps):
            mujoco.mj_step(self.model, self.data)
        self.data.ctrl[:] = 0.0
        self._settled_state = self._capture_state()

    def _release_ball(self, layout: TrialLayout) -> None:
        address = int(self.ball_joint.qposadr[0])
        dof = int(self.ball_joint.dofadr[0])
        self.data.qpos[address:address + 3] = (0.0, 0.0, .55)
        self.data.qpos[address + 3:address + 7] = (1.0, 0.0, 0.0, 0.0)
        self.data.qvel[dof:dof + 6] = 0.0
        self.data.qvel[dof:dof + 3] = layout.ball_linear_velocity
        self.data.qvel[dof + 3:dof + 6] = layout.ball_angular_velocity

    def reset(self, layout: TrialLayout | None = None) -> None:
        """Restore settled robots then release the ball for a fresh trial."""
        if self._settled_state is None:
            self._settle_robots()
        self._restore_state(self._settled_state)
        self._release_ball(layout or TrialLayout())
        mujoco.mj_forward(self.model, self.data)

    def _rotation(self, role):
        return self.data.xmat[self.agents[role].body_id].reshape(3, 3)

    def _position(self, role):
        return self.data.xpos[self.agents[role].body_id].copy()

    def _velocity(self, role):
        return self.data.cvel[self.agents[role].body_id, 3:].copy()

    def _ball_velocity(self):
        address = int(self.ball_joint.dofadr[0])
        return self.data.qvel[address:address + 3].copy()

    def inputs(self, role: str) -> np.ndarray:
        """Return the 18 normalised observations seen by one creature."""
        other = "red" if role == "blue" else "blue"
        rotation = self._rotation(role)
        own_position = self._position(role)
        opponent_position = self._position(other)

        def local(vector, scale):
            return np.clip(rotation.T @ vector / scale, -1.0, 1.0)

        spec = self.agents[role]
        wheel_speeds = (
            self.data.qvel[int(self.model.joint(spec.left_joint).dofadr[0])],
            self.data.qvel[int(self.model.joint(spec.right_joint).dofadr[0])],
        )
        yaw_and_wheels = np.clip(
            np.asarray((self.data.cvel[spec.body_id, 2], *wheel_speeds)) / (5.0, self.wheel_speed_scale, self.wheel_speed_scale),
            -1.0, 1.0,
        )
        return np.concatenate((
            local(self.data.xpos[self.ball_id] - own_position, self.position_scale),
            local(self.goal_positions[role] - own_position, self.position_scale),
            local(self._ball_velocity(), self.velocity_scale),
            local(self._velocity(role), self.velocity_scale),
            yaw_and_wheels,
            local(opponent_position - own_position, self.position_scale)[:2],
            (1.0,),
        ))

    def apply_outputs(self, role: str, outputs) -> None:
        """Map two neural outputs in [-1, 1] to MuJoCo wheel controls."""
        values = np.clip(np.asarray(outputs, dtype=float), -1.0, 1.0)
        if values.shape != (2,):
            raise ValueError("Football controller must produce two wheel outputs")
        for actuator, value in zip(self.agents[role].actuator_ids, values):
            low, high = self.model.actuator_ctrlrange[actuator]
            self.data.ctrl[actuator] = low + (value + 1.0) * .5 * (high - low)

    def _contact_flags(self):
        ball_contacts = {role: False for role in ROLES}
        player_contact = False
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            first, second = int(contact.geom1), int(contact.geom2)
            for role in ROLES:
                mask = self.geom_masks[role]
                if (first == self.ball_geom and mask[second]) or (second == self.ball_geom and mask[first]):
                    ball_contacts[role] = True
            if (self.geom_masks["blue"][first] and self.geom_masks["red"][second]) or (self.geom_masks["blue"][second] and self.geom_masks["red"][first]):
                player_contact = True
        return ball_contacts, player_contact

    def scored_by(self) -> str | None:
        """Apply the complete-ball-over-line scoring rule at either goal."""
        ball = self.data.xpos[self.ball_id]
        if abs(ball[1]) + self.ball_radius >= self.goal_half_width:
            return None
        if ball[2] + self.ball_radius >= self.crossbar_bottom:
            return None
        if ball[0] - self.ball_radius > self.goal_lines["blue"]:
            return "blue"
        if ball[0] + self.ball_radius < self.goal_lines["red"]:
            return "red"
        return None

    def _tilt(self, role: str) -> float:
        return math.degrees(math.acos(float(np.clip(self._rotation(role)[2, 2], -1.0, 1.0))))

    def run_match(self, blue: Genome, red: Genome, context: CoevolutionContext,
                  layout: TrialLayout = TrialLayout(), trial_index: int = 0,
                  retain_trace: bool = True) -> MatchReport:
        """Run one complete match and return its typed fitness report."""
        for dna in (blue, red):
            dna.validate(INPUT_NAMES, OUTPUT_NAMES)
        self.reset(layout)
        networks = {"blue": RecurrentNetwork(blue), "red": RecurrentNetwork(red)}
        total_steps = self.steps_for(layout.duration_seconds)
        initial_positions = {role: self._position(role) for role in ROLES}
        previous_positions = {role: value.copy() for role, value in initial_positions.items()}
        initial_ball = self.data.xpos[self.ball_id].copy()
        previous_ball = initial_ball.copy()
        values = self._initial_metrics(initial_positions, initial_ball)
        trace = []
        ball_path = max_ball_speed = 0.0
        scorer = first_goal_step = None
        termination = "completed"
        failure = None
        elapsed_steps = 0
        invalid = False

        for step in range(1, total_steps + 1):
            if (step - 1) % self.interval_steps == 0:
                for role in ROLES:
                    outputs = networks[role].step(self.inputs(role), self.interval_steps * self.model.opt.timestep)
                    self.apply_outputs(role, outputs)
            mujoco.mj_step(self.model, self.data)
            elapsed_steps = step
            if not self._state_is_valid():
                invalid, termination, failure = True, "invalid_state", "non-finite state or excessive velocity"
                break

            ball = self.data.xpos[self.ball_id].copy()
            ball_velocity = self._ball_velocity()
            ball_path += float(np.linalg.norm(ball - previous_ball))
            previous_ball = ball
            max_ball_speed = max(max_ball_speed, float(np.linalg.norm(ball_velocity)))
            contacts, bots_touching = self._contact_flags()
            self._update_metrics(values, previous_positions, ball, contacts, bots_touching)

            scorer = self.scored_by() or scorer
            if scorer and first_goal_step is None:
                first_goal_step, termination = step, "goal"
            if step % self.interval_steps == 0 or step == total_steps or scorer:
                trace.append(self._trace_sample(step, ball, contacts, scorer))
            if bool(np.max(np.abs(ball[:2])) > self.pitch_limit) or any(values[role]["out"] for role in ROLES):
                termination, failure = "out_of_bounds", "ball or player left pitch limit"
                break
            if scorer and self.stop_on_goal:
                break

        agents = self._make_agent_reports(values, initial_positions, elapsed_steps, invalid)
        goal_side = "right" if scorer == "blue" else "left" if scorer == "red" else None
        return MatchReport(context, trial_index, layout.duration_seconds,
                           elapsed_steps * self.model.opt.timestep, elapsed_steps,
                           termination, scorer, goal_side, first_goal_step,
                           _tuple(initial_ball), _tuple(self.data.xpos[self.ball_id]),
                           ball_path, max_ball_speed, agents["blue"], agents["red"],
                           trace if retain_trace else [], failure)

    def _initial_metrics(self, initial_positions, initial_ball):
        return {
            role: {
                "path": 0.0, "speed": 0.0, "tilt": 0.0,
                "goal_initial": _planar_distance(initial_positions[role], self.goal_positions[role]),
                "goal_min": _planar_distance(initial_positions[role], self.goal_positions[role]),
                "ball_goal_initial": _planar_distance(initial_ball, self.goal_positions[role]),
                "ball_goal_min": _planar_distance(initial_ball, self.goal_positions[role]),
                "ball_min": _planar_distance(initial_ball, initial_positions[role]),
                "events": 0, "ball_seconds": 0.0, "near_seconds": 0.0,
                "bot_events": 0, "effort": 0.0, "effort_max": 0.0,
                "had_ball": False, "had_bot": False, "out": False,
            }
            for role in ROLES
        }

    def _state_is_valid(self) -> bool:
        return (np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel))
                and np.max(np.abs(self.data.qvel), initial=0.0) <= self.max_velocity)

    def _update_metrics(self, values, previous_positions, ball, contacts, bots_touching) -> None:
        for role in ROLES:
            position = self._position(role)
            info = values[role]
            info["path"] += float(np.linalg.norm(position - previous_positions[role]))
            previous_positions[role] = position
            info["speed"] = max(info["speed"], float(np.linalg.norm(self._velocity(role))))
            info["tilt"] = max(info["tilt"], self._tilt(role))
            info["goal_min"] = min(info["goal_min"], _planar_distance(position, self.goal_positions[role]))
            info["ball_goal_min"] = min(info["ball_goal_min"], _planar_distance(ball, self.goal_positions[role]))
            ball_distance = _planar_distance(position, ball)
            info["ball_min"] = min(info["ball_min"], ball_distance)
            if ball_distance <= .35:
                info["near_seconds"] += self.model.opt.timestep
            if contacts[role]:
                info["ball_seconds"] += self.model.opt.timestep
            info["events"] += int(contacts[role] and not info["had_ball"])
            info["bot_events"] += int(bots_touching and not info["had_bot"])
            info["had_ball"] = contacts[role]
            info["had_bot"] = bots_touching
            effort = float(np.mean(np.abs(self.data.ctrl[list(self.agents[role].actuator_ids)]) / 20.0))
            info["effort"] += effort
            info["effort_max"] = max(info["effort_max"], effort)
            info["out"] = info["out"] or bool(np.max(np.abs(position[:2])) > self.pitch_limit)

    def _trace_sample(self, step, ball, contacts, scorer) -> MatchStepSample:
        return MatchStepSample(
            step, step * self.model.opt.timestep,
            _tuple(self._position("blue")), _tuple(self._position("red")), _tuple(ball),
            _tuple(self.data.ctrl[list(self.agents["blue"].actuator_ids)]),
            _tuple(self.data.ctrl[list(self.agents["red"].actuator_ids)]),
            _planar_distance(ball, self.goal_positions["blue"]),
            _planar_distance(ball, self.goal_positions["red"]),
            contacts["blue"], contacts["red"], scorer,
        )

    def _make_agent_reports(self, values, initial_positions, elapsed_steps, invalid):
        agents = {}
        for role in ROLES:
            info = values[role]
            position = self._position(role)
            ball = self.data.xpos[self.ball_id]
            agents[role] = AgentRunMetrics(
                role, _tuple(initial_positions[role]), _tuple(position), info["path"],
                info["speed"], info["tilt"], info["goal_initial"],
                _planar_distance(position, self.goal_positions[role]), info["goal_min"],
                info["ball_goal_initial"], _planar_distance(ball, self.goal_positions[role]),
                info["ball_goal_min"], info["ball_min"], info["events"],
                info["ball_seconds"], info["near_seconds"], info["bot_events"],
                info["effort"] / max(1, elapsed_steps), info["effort_max"], invalid,
                bool(info["out"]),
            )
        return agents

    def evaluate_pair(self, blue: Genome, red: Genome, context: CoevolutionContext,
                      layouts, retain_traces=False):
        reports = [self.run_match(blue, red, context, layout, index, retain_traces)
                   for index, layout in enumerate(layouts)]
        scores = {
            role: float(np.mean([calculate_fitness(report, role) for report in reports]))
            for role in ROLES
        }
        return scores, reports


_WORKER_SIMULATION = None


def _initialise_worker(config: dict) -> None:
    global _WORKER_SIMULATION
    _WORKER_SIMULATION = Simulation(**config)


def _evaluate_worker(payload):
    role, active_data, opponent_data, context_data, layout_data = payload
    active = Genome.from_dict(active_data)
    opponent = Genome.from_dict(opponent_data)
    blue, red = (active, opponent) if role == "blue" else (opponent, active)
    layouts = [TrialLayout(**item) for item in layout_data]
    scores, reports = _WORKER_SIMULATION.evaluate_pair(blue, red, CoevolutionContext(**context_data), layouts)
    return scores[role], reports


def _evaluate_locally(simulation: Simulation, payload):
    role, active_data, opponent_data, context_data, layout_data = payload
    active = Genome.from_dict(active_data)
    opponent = Genome.from_dict(opponent_data)
    blue, red = (active, opponent) if role == "blue" else (opponent, active)
    layouts = [TrialLayout(**item) for item in layout_data]
    scores, reports = simulation.evaluate_pair(blue, red, CoevolutionContext(**context_data), layouts)
    return scores[role], reports


class ThreadedSim:
    """Persistent worker pool, the co-evolution counterpart of ``ThreadedSim``."""

    def __init__(self, pool_size: int = 1, simulation_config: dict | None = None):
        self.config = dict(simulation_config or {})
        self.pool_size = int(pool_size)
        self.local = Simulation(**self.config)
        self.pool = None
        if self.pool_size > 1:
            from multiprocessing import Pool
            self.pool = Pool(self.pool_size, _initialise_worker, (self.config,))

    def eval_population(self, role: str, population, opponent: Genome,
                        contexts, layouts) -> dict:
        """Evaluate all creatures in one population against one champion."""
        started = time.perf_counter()
        payloads = [
            (role, creature.dna.to_dict(), opponent.to_dict(), asdict(context),
             [layout.to_dict() for layout in layouts])
            for creature, context in zip(population.creatures, contexts)
        ]
        if self.pool is None:
            values = [_evaluate_locally(self.local, payload) for payload in payloads]
        else:
            chunksize = max(1, len(payloads) // (self.pool_size * 4))
            values = list(self.pool.imap(_evaluate_worker, payloads, chunksize))
        for creature, (fitness, reports) in zip(population.creatures, values):
            creature.fitness = float(fitness)
            creature.reports = reports
        seconds = time.perf_counter() - started
        steps = sum(report.simulation_steps for _, reports in values for report in reports)
        return {"evaluation_seconds": seconds, "physics_steps": steps,
                "physics_steps_per_second": steps / max(seconds, 1e-9)}

    def evaluate_pair_with_trace(self, blue: Genome, red: Genome,
                                 context: CoevolutionContext, layouts):
        return self.local.evaluate_pair(blue, red, context, layouts, retain_traces=True)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.close()
            self.pool.join()

    def __enter__(self):
        return self

    def __exit__(self, *unused):
        self.close()
