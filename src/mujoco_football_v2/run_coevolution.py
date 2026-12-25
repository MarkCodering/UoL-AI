"""Evolve blue and red football-controller populations by co-evolution."""
from __future__ import annotations

import argparse
import csv
import json
import os
from datetime import datetime
from pathlib import Path
import random

import numpy as np

from creature import INPUT_NAMES, OUTPUT_NAMES
from genome import Genome
from metrics import CoevolutionContext
from population import Population
from simulation import Simulation, ThreadedSim, TrialLayout


HERE = Path(__file__).resolve().parent


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=100,
                        help="Number of alternating blue/red evolution cycles.")
    parser.add_argument("--population-size", type=int, default=256,
                        help="Number of controllers evolved for each colour.")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1),
                        help="Persistent CPU worker processes used for evaluation.")
    parser.add_argument("--neurons", type=int, default=8,
                        help="Initial recurrent neurons in each random genome.")
    parser.add_argument("--max-neurons", type=int, default=32,
                        help="Maximum neurons allowed after structural mutation.")
    parser.add_argument("--trial-seconds", type=float, default=12.0,
                        help="Simulated duration of each ball-drop trial in seconds.")
    parser.add_argument("--settle-seconds", type=float, default=.25,
                        help="Zero-control settling time before each ball drop.")
    parser.add_argument("--control-hz", type=float, default=10.0,
                        help="Controller update frequency; wheel controls are held between updates.")
    parser.add_argument("--drop-variants", type=int, default=3,
                        help="Common randomised ball-drop fixtures evaluated per controller.")
    parser.add_argument("--ball-spin", type=float, default=12.0,
                        help="Maximum initial ball angular speed in radians per second.")
    parser.add_argument("--ball-horizontal-speed", type=float, default=.5,
                        help="Maximum initial horizontal ball-launch speed in metres per second.")
    parser.add_argument("--position-scale", type=float, default=2.0,
                        help="Metres mapped to one for normalised position observations.")
    parser.add_argument("--velocity-scale", type=float, default=3.0,
                        help="Metres per second mapped to one for velocity observations.")
    parser.add_argument("--wheel-speed-scale", type=float, default=20.0,
                        help="Network-output scale used to command wheel velocity actuators.")
    parser.add_argument("--max-velocity", type=float, default=40.0,
                        help="Abort a trial if a body exceeds this physical speed limit.")
    parser.add_argument("--pitch-limit", type=float, default=3.0,
                        help="Abort a trial if a robot or ball leaves this pitch extent.")
    parser.add_argument("--no-stop-on-goal", action="store_true",
                        help="Continue a trial after a goal instead of ending it immediately.")
    parser.add_argument("--survival-ratio", type=float, default=.2,
                        help="Fraction of the population retained as roulette-selection parents.")
    parser.add_argument("--no-elitism", action="store_true",
                        help="Do not copy each side's current champion unchanged into its children.")
    parser.add_argument("--mutation-rate", type=float, default=.1,
                        help="Probability/strength controlling ordinary genome mutation.")
    parser.add_argument("--node-add-rate", type=float,
                        help="Chance of adding a recurrent neuron during mutation (default: genome setting).")
    parser.add_argument("--node-remove-rate", type=float,
                        help="Chance of removing a recurrent neuron during mutation (default: genome setting).")
    parser.add_argument("--crossover-ratio", type=float, default=.5,
                        help="Fraction of children produced by crossover rather than mutation alone.")
    parser.add_argument("--recombination-mutation-scale", type=float, default=.5,
                        help="Mutation-strength multiplier applied after crossover.")
    parser.add_argument("--seed", type=int,
                        help="Random seed for reproducible populations and ball drops.")
    parser.add_argument("--blue-seed-genome", type=Path,
                        help="Optional compatible JSON genome used to seed the blue population.")
    parser.add_argument("--red-seed-genome", type=Path,
                        help="Optional compatible JSON genome used to seed the red population.")
    parser.add_argument("--output-dir", type=Path,
                        help="New directory for configuration, history, champions and reports.")
    return parser


def validate(args) -> None:
    positive = (
        args.cycles, args.population_size, args.workers, args.neurons,
        args.max_neurons, args.trial_seconds, args.control_hz,
        args.position_scale, args.velocity_scale, args.wheel_speed_scale,
        args.max_velocity, args.pitch_limit, args.drop_variants,
    )
    if min(positive) <= 0 or args.settle_seconds < 0:
        raise ValueError("counts, durations, and scales must be positive")
    if args.max_neurons < args.neurons:
        raise ValueError("--max-neurons must be at least --neurons")
    if args.ball_spin < 0 or args.ball_horizontal_speed < 0:
        raise ValueError("ball spin and speed must be non-negative")
    for name in ("survival_ratio", "mutation_rate", "crossover_ratio", "recombination_mutation_scale", "node_add_rate", "node_remove_rate"):
        value = getattr(args, name)
        if value is not None and not 0 <= value <= 1:
            raise ValueError(f"--{name.replace('_', '-')} must be in [0, 1]")


def make_output_directory(requested: Path | None) -> Path:
    directory = requested or HERE / "evolution-output" / datetime.now().strftime("%Y%m%d-%H%M%S")
    if directory.exists():
        raise FileExistsError(f"Output directory already exists: {directory}")
    directory.mkdir(parents=True)
    return directory


def simulation_config(args) -> dict:
    return {
        "mjcf": str((HERE / "scene.xml").resolve()),
        "settle_seconds": args.settle_seconds,
        "control_hz": args.control_hz,
        "position_scale": args.position_scale,
        "velocity_scale": args.velocity_scale,
        "wheel_speed_scale": args.wheel_speed_scale,
        "max_velocity": args.max_velocity,
        "pitch_limit": args.pitch_limit,
        "stop_on_goal": not args.no_stop_on_goal,
    }


def make_layouts(args) -> list[TrialLayout]:
    """Generate common random ball drops once, so a generation is fair."""
    rng = random.Random(None if args.seed is None else args.seed + 9187)
    layouts = []
    for _ in range(args.drop_variants):
        spin = tuple(rng.uniform(-args.ball_spin, args.ball_spin) for _ in range(3))
        angle = rng.uniform(0.0, 2.0 * np.pi)
        speed = rng.uniform(.35, 1.0) * args.ball_horizontal_speed
        velocity = (speed * np.cos(angle), speed * np.sin(angle), 0.0)
        layouts.append(TrialLayout(args.trial_seconds, spin, velocity))
    return layouts


def make_population(size: int, neurons: int, seed_path: Path | None, args) -> Population:
    if seed_path is None:
        return Population(size, neurons)
    genome = Genome.load(seed_path).upgrade_interface(INPUT_NAMES, OUTPUT_NAMES)
    return Population.from_seed(size, genome, args.mutation_rate, args.max_neurons,
                                args.node_add_rate, args.node_remove_rate)


def contexts(cycle: int, role: str, args, opponent_cycle: int,
             steps_per_creature: int, total_steps: int):
    phase = 2 * cycle + (0 if role == "blue" else 1)
    return [
        CoevolutionContext(
            cycle, args.cycles, role, index, args.population_size,
            opponent_cycle,
            (phase * args.population_size + index) * steps_per_creature,
            total_steps,
        )
        for index in range(args.population_size)
    ]


def summarise(population: Population, role: str):
    creatures = population.sort()
    fitnesses = np.asarray([creature.fitness for creature in creatures])
    sizes = np.asarray([len(creature.dna.neurons) for creature in creatures])
    champion = creatures[0]
    reports = champion.reports
    stats = {
        f"{role}_best": float(fitnesses[0]),
        f"{role}_mean": float(fitnesses.mean()),
        f"{role}_median": float(np.median(fitnesses)),
        f"{role}_positive": int(np.count_nonzero(fitnesses > 0)),
        f"{role}_best_neurons": len(champion.dna.neurons),
        f"{role}_mean_neurons": float(sizes.mean()),
        f"{role}_maximum_neurons": int(sizes.max()),
        f"{role}_goals": sum(report.scoring_player == role for report in reports),
        f"{role}_conceded": sum(report.scoring_player not in (None, role) for report in reports),
        f"{role}_trials": len(reports),
    }
    return champion, stats


def save_champions(destination: Path, cycle: int, blue: Genome, red: Genome,
                   reports, scores) -> None:
    folder = destination / "champions" / f"cycle_{cycle:04d}"
    folder.mkdir(parents=True)
    blue.save(folder / "blue.json")
    red.save(folder / "red.json")
    (folder / "match_report.json").write_text(json.dumps({
        "scores": scores,
        "trials": [report.to_dict() for report in reports],
    }, indent=2))
    blue.save(destination / "blue_champion.json")
    red.save(destination / "red_champion.json")


def main() -> None:
    args = build_parser().parse_args()
    validate(args)
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
    if args.no_elitism:
        args.survival_ratio = 0.0

    destination = make_output_directory(args.output_dir)
    config = simulation_config(args)
    metadata = Simulation(**config)
    layouts = make_layouts(args)
    blue_population = make_population(args.population_size, args.neurons, args.blue_seed_genome, args)
    red_population = make_population(args.population_size, args.neurons, args.red_seed_genome, args)
    red_champion = random.choice(red_population.creatures).dna.copy()
    red_champion_cycle = -1
    red_champion.save(destination / "initial_red.json")

    steps_per_creature = sum(metadata.steps_for(layout.duration_seconds) for layout in layouts)
    total_steps = 2 * args.cycles * args.population_size * steps_per_creature
    saved_args = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    saved_args.update({
        "project": "mujoco-football-coevolution",
        "task": "two-goal",
        "mjcf": config["mjcf"],
        "stop_on_goal": config["stop_on_goal"],
        "output_dir": str(destination.resolve()),
        "trial_layouts": [layout.to_dict() for layout in layouts],
        "input_names": list(INPUT_NAMES),
        "output_names": list(OUTPUT_NAMES),
        "roles": ["blue", "red"],
        "alternating_schedule": "blue population vs latest red champion, then red population vs new blue champion",
        "steps_per_creature": steps_per_creature,
        "ball_radius": metadata.ball_radius,
        "ball_drop_position": [0.0, 0.0, .55],
    })
    (destination / "config.json").write_text(json.dumps(saved_args, indent=2))

    fields = ["cycle"] + [
        f"{role}_{field}"
        for role in ("blue", "red")
        for field in ("best", "mean", "median", "positive", "best_neurons", "mean_neurons", "maximum_neurons", "goals", "conceded", "trials")
    ] + ["blue_evaluation_seconds", "red_evaluation_seconds", "physics_steps", "physics_steps_per_second"]

    print(f"Two-goal co-evolution: cycles={args.cycles}; population/side={args.population_size}; workers={args.workers}; saving to {destination}", flush=True)
    with ThreadedSim(args.workers, config) as simulation, (destination / "history.csv").open("w", newline="") as history:
        writer = csv.DictWriter(history, fieldnames=fields)
        writer.writeheader()
        for cycle in range(args.cycles):
            # 1. Evaluate blue creatures against the latest red champion.
            blue_contexts = contexts(cycle, "blue", args, red_champion_cycle, steps_per_creature, total_steps)
            blue_timing = simulation.eval_population("blue", blue_population, red_champion, blue_contexts, layouts)
            blue_creature, blue_stats = summarise(blue_population, "blue")
            blue_champion = blue_creature.dna.copy()

            # 2. Keep that champion, then reproduce the blue population.
            if cycle + 1 < args.cycles:
                blue_population.next_generation(args.survival_ratio, args.mutation_rate,
                                                args.crossover_ratio, args.recombination_mutation_scale,
                                                args.max_neurons, args.node_add_rate,
                                                args.node_remove_rate,
                                                elite=None if args.no_elitism else blue_champion)

            # 3. Red now evolves against the newly selected blue champion.
            red_contexts = contexts(cycle, "red", args, cycle, steps_per_creature, total_steps)
            red_timing = simulation.eval_population("red", red_population, blue_champion, red_contexts, layouts)
            red_creature, red_stats = summarise(red_population, "red")
            red_champion = red_creature.dna.copy()
            red_champion_cycle = cycle
            if cycle + 1 < args.cycles:
                red_population.next_generation(args.survival_ratio, args.mutation_rate,
                                               args.crossover_ratio, args.recombination_mutation_scale,
                                               args.max_neurons, args.node_add_rate,
                                               args.node_remove_rate,
                                               elite=None if args.no_elitism else red_champion)

            # 4. Save the CPU replayable champion pair and a full trace.
            scores, reports = simulation.evaluate_pair_with_trace(blue_champion, red_champion, red_contexts[0], layouts)
            save_champions(destination, cycle, blue_champion, red_champion, reports, scores)
            steps = blue_timing["physics_steps"] + red_timing["physics_steps"]
            seconds = blue_timing["evaluation_seconds"] + red_timing["evaluation_seconds"]
            row = {
                "cycle": cycle, **blue_stats, **red_stats,
                "blue_evaluation_seconds": blue_timing["evaluation_seconds"],
                "red_evaluation_seconds": red_timing["evaluation_seconds"],
                "physics_steps": steps,
                "physics_steps_per_second": steps / max(seconds, 1e-9),
            }
            writer.writerow(row)
            history.flush()
            print(
                f"cycle {cycle:4}: blue best={blue_stats['blue_best']:.4f} mean={blue_stats['blue_mean']:.4f} "
                f"goals={blue_stats['blue_goals']}/{blue_stats['blue_trials']} conceded={blue_stats['blue_conceded']} | "
                f"red best={red_stats['red_best']:.4f} mean={red_stats['red_mean']:.4f} "
                f"goals={red_stats['red_goals']}/{red_stats['red_trials']} conceded={red_stats['red_conceded']} "
                f"throughput={row['physics_steps_per_second']:,.0f} steps/s",
                flush=True,
            )


if __name__ == "__main__":
    main()
