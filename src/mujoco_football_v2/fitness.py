"""Student-editable fitness function for symmetric co-evolved football."""
from __future__ import annotations

import math

from metrics import MatchReport

def calculate_fitness(report: MatchReport, role: str) -> float:
    """ point this at your chosen fitness function"""
    return calculate_fitness_follow_ball(report, role)

def calculate_fitness_follow_ball(report: MatchReport, role: str) -> float:
    """simple fitness function that rewards ball following"""
    player = report.agent(role)

    if player.invalid_state or player.out_of_bounds:
        return 0.0

    time_near_ball = (
        player.ball_proximity_seconds
        / max(report.elapsed_seconds, 1e-9)
    )

    contact_bonus = min(player.ball_contact_events, 4) * 0.1

    return time_near_ball + contact_bonus
    

def calculate_fitness_complex(report: MatchReport, role: str) -> float:
    """Reward scoring and useful football behaviour for ``blue`` or ``red``.

    A player gets no reward after conceding, becoming invalid, or leaving the
    pitch.  The remaining terms reward moving the ball and player toward that
    player's attacking goal, approaching/contacting the ball, and scoring.
    Students can change this deliberately isolated function for coursework.
    """
    player = report.agent(role)
    if player.invalid_state or player.out_of_bounds:
        return 0.0
    if report.scoring_player not in (None, role):
        return 0.0

    ball_progress = max(
        0.0,
        (player.initial_ball_target_distance - player.minimum_ball_target_distance)
        / max(player.initial_ball_target_distance, 1e-9),
    )
    player_progress = max(
        0.0,
        (player.initial_target_goal_distance - player.minimum_target_goal_distance)
        / max(player.initial_target_goal_distance, 1e-9),
    )
    proximity = min(1.0, player.ball_proximity_seconds / max(report.elapsed_seconds, 1e-9))
    contact = .25 if player.ball_contact_events else 0.0
    goal = 3.0 if report.scoring_player == role else 0.0
    value = goal + min(1.0, ball_progress) + .5 * min(1.0, player_progress) + .5 * proximity + contact
    return float(value) if math.isfinite(value) else 0.0
