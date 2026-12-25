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
├── .python-version
├── README.md
├── pyproject.toml
├── uv.lock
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

### 1. Install dependencies with uv

Packages and the virtual environment are managed with [uv](https://docs.astral.sh/uv/getting-started/installation/). From the repository root:

```bash
uv sync
```

This creates `.venv/` using the Python version in `.python-version` and the exact package versions in `uv.lock`. Prefix commands with `uv run` (from any subdirectory) instead of activating the environment. Use `uv add <package>` / `uv remove <package>` to change dependencies, and commit both `pyproject.toml` and `uv.lock`. These steps replace the `venv`/`pip` commands in the supplied starter guides.

For rendering genome diagrams (`visualise_genome.py`) to SVG/PNG/PDF, also install the OS Graphviz binary (`dot`):

- **macOS:** `brew install graphviz`
- **Ubuntu/Debian:** `sudo apt install graphviz`
- **Windows:** `choco install graphviz`

### 2. Run a baseline co-evolution test

```bash
cd src/mujoco_football_v2
uv run python starter.py
uv run python run_coevolution.py --population-size 10 --cycles 5
```

### 3. Replay evolved champions

```bash
# macOS requires mjpython for the interactive MuJoCo viewer
uv run mjpython realtime.py evolution-output/<run-directory>/

# Linux / Windows
uv run python realtime.py evolution-output/<run-directory>/
```

See [docs/PRD.md — Open Questions](docs/PRD.md#12-open-questions) for noted discrepancies between the specification and starter archive (including replay key bindings, `neural.py` vs `network.py`, and missing `brain_to_html.py` / sample test fixture).

## Verified Environment & Test Status

Tested locally on macOS arm64 with Python `3.12.15`, `mujoco 4.2.0`, `numpy 2.5.5`, and `graphviz 0.21` (`.venv/` is gitignored):

- **`starter.py`:** passed (`completed steps=125`).
- **`run_coevolution.py` smoke run** (`--population-size 2 --cycles 1 --workers 1 --trial-seconds 0.05 --drop-variants 1`): passed, producing the expected run directory structure.
- **`realtime.py --headless --seconds 0.1`:** passed.
- **`visualise_genome.py --output <file>.dot`:** passed (SVG/PNG/PDF output additionally requires installing the OS Graphviz `dot` binary).
- **`uv run python -m unittest discover -v`:** **13/13 core tests passed** (`test_coevolution`, `test_creature`, `test_genome`, `test_population`, `test_simulation`); **3 expected errors** from artifacts absent in the supplied zip archive:
  - `test_brain_to_html`: `ModuleNotFoundError: No module named 'brain_to_html'` ([OQ-6](docs/PRD.md#12-open-questions))
  - `test_visualise_genome` (2 tests): missing `evolution-output/20261106-153227/champions/cycle_0044/blue.json` ([OQ-7](docs/PRD.md#12-open-questions))
