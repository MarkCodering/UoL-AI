"""A fixed-body football creature whose recurrent controller evolves."""
from __future__ import annotations

from dataclasses import dataclass, field

from genome import Genome
from network import RecurrentNetwork


# The robot scene always provides these same observations and two wheel motors.
INPUT_NAMES = (
    "ball_local_x", "ball_local_y", "ball_local_z",
    "goal_local_x", "goal_local_y", "goal_local_z",
    "ball_velocity_local_x", "ball_velocity_local_y", "ball_velocity_local_z",
    "robot_velocity_local_x", "robot_velocity_local_y", "robot_velocity_local_z",
    "robot_yaw_rate", "left_wheel_speed", "right_wheel_speed",
    "opponent_local_x", "opponent_local_y", "opponent_present",
)
OUTPUT_NAMES = ("left_drive", "right_drive")


@dataclass
class Creature:
    """One GA individual: controller DNA, phenotype, fitness, and reports.

    The physical robot is deliberately not stored here. It is the shared
    MuJoCo body in ``scene.xml``; this object evolves only how that body uses
    its sensors and wheel motors.
    """

    dna: Genome
    fitness: float = 0.0
    reports: list = field(default_factory=list)
    _brain: RecurrentNetwork | None = field(default=None, init=False, repr=False)

    def __init__(self, gene_count: int = 8, dna: Genome | None = None):
        self.dna = Genome.random(INPUT_NAMES, OUTPUT_NAMES, gene_count) if dna is None else dna.copy()
        self.fitness = 0.0
        self.reports = []
        self._brain = None

    def copy(self) -> "Creature":
        """Copy DNA without retaining transient fitness or neural state."""
        return Creature(dna=self.dna)

    def get_brain(self) -> RecurrentNetwork:
        """Develop the DNA into a recurrent phenotype on first use."""
        if self._brain is None:
            self._brain = RecurrentNetwork(self.dna)
        return self._brain

    def reset_brain(self) -> None:
        """Forget recurrent state before an independent match trial."""
        self.get_brain().reset()

    def get_output(self, inputs, dt: float):
        """The neural-controller counterpart of ``Motor.get_output()``."""
        return self.get_brain().step(inputs, dt)

    def update_dna(self, dna: Genome) -> None:
        """Replace DNA and invalidate phenotype, fitness, and old reports."""
        self.dna = dna.copy().validate(INPUT_NAMES, OUTPUT_NAMES)
        self.fitness = 0.0
        self.reports = []
        self._brain = None
