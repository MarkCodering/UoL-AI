"""Typed rollout information supplied to the student-editable fitness rule."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json


@dataclass(frozen=True)
class CoevolutionContext:
    """Where one evaluation occurs in the scheduled co-evolution run."""

    cycle: int
    total_cycles: int
    active_role: str
    active_individual_index: int
    population_size: int
    opponent_champion_cycle: int
    scheduled_physics_steps_before: int
    total_planned_physics_steps: int


@dataclass
class AgentRunMetrics:
    """Measurements for one player in one blue-versus-red match."""

    # Player identity: "blue" or "red".
    role: str
    # World-space player position at the start of the active trial.
    initial_position: tuple[float, float, float]
    # World-space player position when the trial ends.
    final_position: tuple[float, float, float]
    # Total distance travelled by the player's body.
    path_length: float
    # Greatest observed linear body speed.
    maximum_speed: float
    # Greatest lean away from upright, in degrees.
    maximum_tilt_degrees: float
    # Initial planar distance from this player to its attacking goal.
    initial_target_goal_distance: float
    # Final planar distance from this player to its attacking goal.
    final_target_goal_distance: float
    # Closest planar approach by this player to its attacking goal.
    minimum_target_goal_distance: float
    # Initial planar distance from the ball to this player's attacking goal.
    initial_ball_target_distance: float
    # Final planar distance from the ball to this player's attacking goal.
    final_ball_target_distance: float
    # Closest planar approach by the ball to this player's attacking goal.
    minimum_ball_target_distance: float
    # Closest planar approach by this player to the ball.
    minimum_ball_distance: float
    # Number of debounced player-to-ball contact episodes.
    ball_contact_events: int
    # Total simulated seconds spent touching the ball.
    ball_contact_seconds: float
    # Total simulated seconds spent within the ball-proximity radius.
    ball_proximity_seconds: float
    # Number of debounced contacts with the opposing player.
    opponent_contact_events: int
    # Mean absolute wheel-control command across the trial.
    mean_control_effort: float
    # Largest absolute wheel-control command issued.
    maximum_control_effort: float
    # Whether non-finite or unsafe physical state invalidated this player.
    invalid_state: bool
    # Whether this player left the permitted pitch area.
    out_of_bounds: bool


@dataclass(frozen=True)
class MatchStepSample:
    """A controller-rate trace sample, retained for fitness experiments."""

    step: int
    time: float
    blue_position: tuple[float, float, float]
    red_position: tuple[float, float, float]
    ball_position: tuple[float, float, float]
    blue_controls: tuple[float, float]
    red_controls: tuple[float, float]
    blue_ball_goal_distance: float
    red_ball_goal_distance: float
    blue_touches_ball: bool
    red_touches_ball: bool
    scoring_player: str | None


@dataclass
class MatchReport:
    """Complete outcome of one symmetric football trial."""

    # Scheduled location of this evaluation within the co-evolution run.
    context: CoevolutionContext
    # Index of this ball-drop layout among the trial fixtures.
    trial_index: int
    # Requested simulated duration before early termination rules apply.
    planned_seconds: float
    # Simulated time actually executed for this trial.
    elapsed_seconds: float
    # Number of MuJoCo physics steps actually executed.
    simulation_steps: int
    # Why the trial stopped: completed, goal, invalid state, or out of bounds.
    termination_reason: str
    # Player that scored, or None when nobody scored.
    scoring_player: str | None
    # Goal line crossed by the ball, when a valid goal was scored.
    goal_side: str | None
    # Physics step at which the first valid goal was detected.
    first_goal_step: int | None
    # Ball position at the start of the active trial.
    ball_initial_position: tuple[float, float, float]
    # Ball position at the end of the active trial.
    ball_final_position: tuple[float, float, float]
    # Total distance travelled by the ball during the trial.
    ball_path_length: float
    # Greatest observed ball speed during the trial.
    maximum_ball_speed: float
    # Full metrics for the blue player.
    blue: AgentRunMetrics
    # Full metrics for the red player.
    red: AgentRunMetrics
    # Compact controller-rate state/action trace for analysis or new fitnesses.
    trace: list[MatchStepSample] = field(default_factory=list)
    # Diagnostic text when the simulator encountered an evaluation failure.
    failure_reason: str | None = None

    def agent(self, role: str) -> AgentRunMetrics:
        return self.blue if role == "blue" else self.red

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)
