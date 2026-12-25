# UoL-AI — CM3020 Co-Evolving Football Players

Coursework repository for **CM3020 Artificial Intelligence** (University of London): co-evolving recurrent neural network controllers for fixed-body robotic football players in MuJoCo.

## Key Documents

- **Product Requirements Document:** [docs/PRD.md](docs/PRD.md)
- **Original Coursework Specification:** [docs/spec/coursework_specification_v7.pdf](docs/spec/coursework_specification_v7.pdf)
- **Starter Code Guide:** [src/mujoco_football_v2/README.md](src/mujoco_football_v2/README.md)
- **Starter Navigation Guide:** [src/mujoco_football_v2/AGENTS.md](src/mujoco_football_v2/AGENTS.md)
- **Creatures Transition Guide:** [src/mujoco_football_v2/TRANSITION_FROM_WK4.md](src/mujoco_football_v2/TRANSITION_FROM_WK4.md)

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── docs/
│   ├── PRD.md
│   └── spec/
│       └── coursework_specification_v7.pdf
└── src/
    └── mujoco_football_v2/
        ├── AGENTS.md
        ├── README.md
        ├── TRANSITION_FROM_WK4.md
        ├── blue_robot.xml
        ├── creature.py
        ├── fitness.py
        ├── genome.py
        ├── metrics.py
        ├── motor_test.py
        ├── network.py
        ├── population.py
        ├── realtime.py
        ├── red_robot.xml
        ├── run_coevolution.py
        ├── scene.xml
        ├── simulation.py
        ├── soccer_ball_texture.png
        ├── starter.py
        ├── visualise_genome.py
        └── tests/
            ├── __init__.py
            ├── test_brain_to_html.py
            ├── test_coevolution.py
            ├── test_creature.py
            ├── test_genome.py
            ├── test_population.py
            ├── test_simulation.py
            └── test_visualise_genome.py
```

`soccer_ball_texture.png` remains co-located with `scene.xml`, `blue_robot.xml`, and `red_robot.xml` because `scene.xml` references those files by relative sibling paths.

## Quickstart

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
python -m pip install mujoco numpy graphviz
```

For rendering genome diagrams (`visualise_genome.py`) to SVG/PNG/PDF, also install the OS Graphviz binary (`dot`):

- **macOS:** `brew install graphviz`
- **Ubuntu/Debian:** `sudo apt install graphviz`
- **Windows:** `choco install graphviz`

### 2. Run a baseline co-evolution test

```bash
cd src/mujoco_football_v2
python starter.py
python run_coevolution.py --population-size 10 --cycles 5
```

### 3. Replay evolved champions

```bash
# macOS requires mjpython for the interactive MuJoCo viewer
mjpython realtime.py evolution-output/<run-directory>/

# Linux / Windows
python realtime.py evolution-output/<run-directory>/
```

See [docs/PRD.md — Open Questions](docs/PRD.md#12-open-questions) for noted discrepancies between the specification and starter archive (including replay key bindings, `neural.py` vs `network.py`, and missing `brain_to_html.py` / sample test fixture).
