# Product Requirements Document (PRD): CM3020 Co-Evolving Football Players

| Field | Value |
| --- | --- |
| **Module** | CM3020 Artificial Intelligence (University of London) |
| **Coursework Title** | Co-evolving football players |
| **Document Status** | Draft (derived strictly from specification v7 and starter archive) |
| **Primary Source** | [coursework_specification_v7.pdf](spec/coursework_specification_v7.pdf) (11 pages, PDF v1.7, LaTeX via pandoc, created 2026-12-10) |
| **Starter Codebase** | [`src/mujoco_football_v2/`](../src/mujoco_football_v2/) (extracted from `_f29a02abf63e4be491a859c84c17f21a_mujoco_football_v2.zip`) |
| **Total Assessment Weight** | 65 points (see [Section 7](#7-assessment-and-marking-criteria-mapped-to-requirements)) |
| **Estimated Effort Guideline** | ~25 hours excluding overnight evolution runs (spec, p. 8) |

> **Traceability Note:** Every requirement in this document traces to [coursework_specification_v7.pdf](spec/coursework_specification_v7.pdf) (cited by section and page) or to verified behavior in the supplied starter archive under [`src/mujoco_football_v2/`](../src/mujoco_football_v2/). Ambiguities, missing specifications, and code/spec discrepancies are recorded explicitly in [Section 12: Open Questions](#12-open-questions). No external requirements or research questions are invented.

---

## 1. Overview and Background

This project delivers the coursework for **CM3020 Artificial Intelligence**, focused on the **co-evolution of recurrent neural network controllers for simulated two-wheeled robotic football players** (spec, *Introduction*, p. 1).

Unlike the earlier PyBullet *creatures* coursework (referenced as `wk4_end` in [`TRANSITION_FROM_WK4.md`](../src/mujoco_football_v2/TRANSITION_FROM_WK4.md)), which evolved both body morphology and simple motor waveforms in a single population, this system (spec, p. 1; `TRANSITION_FROM_WK4.md`):

- Uses a **fixed physical robot morphology** (two drive wheels, a caster, guards, and a boxy chassis) simulated in the **MuJoCo** physics engine.
- Evolves only the **brain (recurrent neural network controller)** using a graph-based genetic algorithm (GA).
- Uses **two competing populations (`blue` and `red`)** undergoing alternating co-evolution in a symmetric two-goal oval arena.
- Bridges the **genetic algorithms** and **game-playing agent** case studies from the course.

The specification serves as both a tutorial and coursework brief (spec, p. 1), and the supplied starter archive provides a working end-to-end simulation, co-evolution runner, replay viewer, genome visualiser, and unit test suite.

---

## 2. Goals and Non-Goals

### 2.1 Primary Goal
Demonstrate the ability to **define a research question** in the domain of evolving neural network controllers for robots and **work toward addressing it in a scientific and structured manner** (spec, *Coursework main goal*, p. 2).

### 2.2 Sub-Goals (spec, p. 2)
1. Set up and run the MuJoCo football simulation.
2. Experiment with evolution runs across different settings.
3. Identify one or more areas to explore more deeply (e.g., fitness function design, robot design, neural architecture) and develop ideas into a research question.
4. Carry out a systematic series of experiments to address the research question.
5. Maintain a lab book containing notes on the experimentation process.
6. Produce documentation of the work (report, video, and lab book).

### 2.3 Non-Goals (Explicitly Out of Scope or Discouraged)
- **Using ball size as the coursework research question:** The spec uses ball size solely as an illustrative example and explicitly advises against using it (*"We do not recommend that you experiment with ball size - please come up with your own idea"*, spec, p. 8).
- **AI-authored research questions, scientific methods, report writing, or video production:** Explicitly prohibited (spec, *Deliverables* and *AI use for the coursework*, p. 2).
- **Use of cloud AI models/harnesses or large local GPU models for coursework programming:** Explicitly prohibited to preserve a level playing field (spec, p. 2).
- **Synthetic/AI voiceover in the submission video:** Explicitly discouraged/disallowed (*"Please use your own voice, not an AI voice"*, spec, p. 2).
- **Repeating the specification verbatim in the report Introduction:** The spec instructs students to describe the system briefly and refer readers to the specification for full details (spec, *Stage 5*, p. 9).
- **Restoring removed legacy tasks:** Per starter [`AGENTS.md`](../src/mujoco_football_v2/AGENTS.md) and [`README.md`](../src/mujoco_football_v2/README.md), the older asymmetric striker-versus-goalkeeper task has been removed; this starter codebase covers the two-goal task.

---

## 3. Stakeholders and Audience

| Stakeholder / Audience | Role | Interest / Need |
| --- | --- | --- |
| **Student (Author)** | Primary implementer, experimenter, and presenter | Sets up the simulation, runs experiments, keeps a lab book, writes the report, and records the video independently within AI-use rules. |
| **Module Markers / Assessors** | Evaluators of deliverables (spec, *Marking criteria*, pp. 10–11) | Review the video, lab book, and report against the 65-point rubric; verify scientific rigour, codebase grounding, and AI-use compliance. |
| **CM3020 Module Team** | Coursework authors and spec maintainers | Provide the specification, starter archive, and assessment criteria; ensure equitable compute and AI-tool conditions across all students. |

---

## 4. Scope and Deliverables

### 4.1 In Scope
- Working local setup of the supplied MuJoCo two-goal football co-evolution codebase ([`src/mujoco_football_v2/`](../src/mujoco_football_v2/)).
- Exploratory runs, codebase inspection, and systematic experimental runs addressing student-defined research question(s).
- Visualisation and replay of evolved controllers and match rollouts to support analysis and presentation.
- Production and submission of the three required deliverables below.

### 4.2 Required Deliverables (spec, *Deliverables*, p. 2)

| ID | Deliverable | Format | Size / Duration | Key Constraints (spec, pp. 2, 8–10) |
| --- | --- | --- | --- | --- |
| **DEL-1** | Video presentation | MP4 | 5 minutes | Own voice required (no AI voice). Plan/script allowed, reading word-for-word not recommended. Should introduce research question(s) and show results (robot video, graphs, brain visualisations) with commentary. |
| **DEL-2** | Lab book | Single document (e.g., scanned handwritten notes or digital notes) | Unspecified | Notes recorded throughout the task showing evidence of process. Polishing is not required. |
| **DEL-3** | Written report | PDF | 2,000 words | **Zero AI tool usage permitted in writing.** Research-paper structure: Abstract, Introduction, Research question(s), Method, Results, Discussion and future work, AI use statement. |

---

## 5. Functional Requirements

Each functional requirement traces directly to a section and page of [coursework_specification_v7.pdf](spec/coursework_specification_v7.pdf).

### 5.1 Environment Setup & Baseline Execution
- **FR-1 — Local Simulation Setup:** Set up a Python virtual environment (tested by authors with Python 3.12 and 3.14 on Windows, macOS, and Linux) and install `mujoco`, `numpy`, and `graphviz` (plus OS Graphviz `dot` binary for rendering SVGs). *(Spec, Stage 1, pp. 3–4; Stage 2, p. 7.)*
- **FR-2 — Baseline Co-Evolution Run:** Execute `run_coevolution.py` with a small test configuration (e.g., `--population-size 10 --cycles 5`) and generate a timestamped output directory containing `config.json`, `history.csv`, `initial_red.json`, `blue_champion.json`, `red_champion.json`, and per-cycle `champions/cycle_NNNN/` folders (`blue.json`, `red.json`, `match_report.json`). *(Spec, Stage 1, pp. 4–5.)*
- **FR-3 — Realtime 3D Replay:** Replay evolved champion pairs interactively using `realtime.py` (or `mjpython realtime.py` on macOS) with camera pan/zoom, pause/unpause, cycle/layout stepping, and control-signal inspection in the viewer UI. *(Spec, Stage 1, p. 5; see [OQ-5](#12-open-questions) on key bindings.)*
- **FR-4 — Neural Network Visualisation:** Render evolved genome JSON files to graph diagrams (e.g., SVG) using `visualise_genome.py --output <file> <genome.json>` with Graphviz installed. *(Spec, Stage 2, p. 7.)*

### 5.2 Code Comprehension & Initial Exploration
- **FR-5 — Codebase Understanding:** Review the transition guide (`TRANSITION_FROM_WK4.md`) and core modules: `starter.py`, `run_coevolution.py`, `simulation.py`, `metrics.py`, `scene.xml`, `blue_robot.xml`, `red_robot.xml`, `fitness.py`, `genome.py`, and `network.py` (referred to as `neural.py` in spec; see [OQ-4](#12-open-questions)). *(Spec, Stage 2, pp. 6–7.)*
- **FR-6 — Initial Exploratory Experiments:** Run multiple co-evolution trials varying parameters (e.g., population size, cycles, mutation rates) and swapping/comparing fitness functions in `fitness.py`; observe both player behavior and evolved brain graphs. *(Spec, Stage 3, p. 8.)*

### 5.3 Research Question & Systematic Experimentation
- **FR-7 — Research Question Formulation:** Define one or more clear, measurable research questions grounded in the provided repository and simulated ball game, emerging from Stage 3 experimentation. Avoid using the illustrative ball-size example. *(Spec, Stage 4, p. 8; Marking criteria, p. 10.)*
- **FR-8 — Experimental Method Specification:** Specify the investigation method before concluding experiments, including which parameters/components are varied, the experimental steps, repeated runs where appropriate, and the metrics collected to evaluate results. *(Spec, Stage 4, p. 8; Stage 5, p. 9.)*
- **FR-9 — Experimental Execution & Evaluation:** Execute the specified experiments systematically and evaluate the resulting quantitative and qualitative data against the research question(s). *(Spec, Stage 4, p. 8.)*

### 5.4 Documentation & Deliverables
- **FR-10 — Lab Book Maintenance:** Maintain contemporaneous notes throughout Stages 2, 3, and 4 capturing observations, runs, decisions, and findings. Compile into a single document for submission (if handwritten, scan into one document). *(Spec, Deliverables, p. 2; Stages 2–4, pp. 7–8; Stage 5, p. 9.)*
- **FR-11 — Research Paper Report (PDF, 2,000 words):** Produce a PDF report containing all seven required sections: *(Spec, Deliverables, p. 2; Stage 5, pp. 8–9; Marking criteria, pp. 10–11.)*
  - **FR-11a — Abstract:** Single-paragraph summary of the whole paper.
  - **FR-11b — Introduction:** Brief description of the football system (referencing the specification rather than repeating it).
  - **FR-11c — Research Question(s):** Explicit statement of the research question(s).
  - **FR-11d — Method:** Clear description of investigative steps, manipulated variables, and evaluation measurements.
  - **FR-11e — Results:** Clear presentation using data tables, graphs, and visualisations as appropriate.
  - **FR-11f — Discussion and Future Work:** Analysis and attempted explanation of results, alignment with and progress against the research question(s), reflection on working with the simulation, and proposed next steps.
  - **FR-11g — AI Use Statement:** If AI was used for programming/code comprehension: state model name, agent harness, division of work, and experience with the small local model. If AI was **not** used: discuss prior experience with AI and programming (if any) and explain the decision not to use AI.
- **FR-12 — Video Documentation (MP4, 5 minutes):** Record a 5-minute MP4 video using the student's own voice introducing the research question(s) and presenting results—specifically video of the robots playing, graphs, and visualisations of evolved brains—accompanied by reflective commentary. *(Spec, Deliverables, p. 2; Stage 5, p. 9.)*

---

## 6. Non-Functional Requirements and Constraints

| ID | Category | Requirement / Constraint | Source |
| --- | --- | --- | --- |
| **NFR-1** | AI Policy — Permitted Scope | AI may assist with **programming / understanding the codebase only**. It is **not permitted** for selecting a research question, designing the scientific method, writing the report, or producing the video. | Spec, p. 2 |
| **NFR-2** | AI Policy — Model Size & Hosting | Any AI model used for programming must run **locally on the student's own hardware**, have **at most 8B active parameters**, and **not exceed 8 GB of active RAM** when run on CPU. Cloud-oriented harnesses/models (e.g., Codex, Claude Code) and large local GPU models (e.g., Qwen 3.8 27b) are disallowed. *(Spec lists `google/gemma-4-e4b` and `prism-ml/bonsai-27b` under `opencode` + LM Studio `lms` as examples; see [OQ-8](#12-open-questions).)* | Spec, p. 2 |
| **NFR-3** | Academic Integrity — Report & Video | Zero AI tools allowed when writing the 2,000-word PDF report. Video must use the student's own voice (no AI voice). | Spec, p. 2 |
| **NFR-4** | Reproducibility | Use fixed random seeds (`--seed`) and common saved ball-drop layouts (`config.json`) when debugging or comparing runs; keep saved champion JSON files versioned (`mujoco-football-brain`, version 1) for faithful replay. | `run_coevolution.py`; `AGENTS.md` |
| **NFR-5** | Portability | Python 3.12 and 3.14 tested by authors on Windows, macOS, and Linux. macOS interactive replay requires `mjpython`. | Spec, pp. 4–5 |
| **NFR-6** | Numerical & Simulation Stability | Fitness functions must return finite numeric values and handle `invalid_state` and `out_of_bounds` flags safely. Multiprocessing worker payloads must remain serialisable. | `fitness.py`; `AGENTS.md` |
| **NFR-7** | Format & Length Compliance | Report: PDF, 2,000 words. Video: MP4, 5 minutes. Lab book: single submitted document. | Spec, pp. 2, 9 |
| **NFR-8** | Time Budget | Approximately 25 hours of student effort, excluding overnight evolution runs. | Spec, p. 8 |
| **NFR-9** | Repository Hygiene | Exclude generated evolution runs (`evolution-output/`), virtual environments, Python bytecode caches, and OS artifacts from version control. Keep `scene.xml`, `blue_robot.xml`, `red_robot.xml`, and `soccer_ball_texture.png` co-located so relative MJCF references resolve. | `AGENTS.md`; `scene.xml` |

---

## 7. Assessment and Marking Criteria Mapped to Requirements

Total marks: **65 points** (spec, *Marking criteria*, pp. 10–11).

| Criterion | Points | % of Total | Evaluation Focus (spec, p. 10) | Mapped Requirements |
| --- | ---: | ---: | --- | --- |
| Submitted a suitable video | 2 | 3.1% | 5-min MP4, own voice, introduces RQ and presents results with robot video, graphs, brain visualisations, and commentary. | DEL-1, FR-12, NFR-3, NFR-7 |
| Submitted a suitable lab book | 2 | 3.1% | Evidence of experimentation process kept throughout the task (unpolished accepted). | DEL-2, FR-10, NFR-7 |
| Submitted a suitable report | 2 | 3.1% | 2,000-word PDF report, zero AI writing assistance. | DEL-3, FR-11, NFR-3, NFR-7 |
| Abstract | 2 | 3.1% | Effective summary of the entire paper in one paragraph. | FR-11a |
| Introduction | 2 | 3.1% | Brief description of the football system (referring to spec for full detail). | FR-11b |
| Research question | 5 | 7.7% | Grounded in repo & simulated ball game; measurable; emerged from experimentation with the simulation. | FR-7 |
| Method | 10 | 15.4% | Clear explanation of how RQ(s) are investigated, steps carried out, and what is measured/evaluated. | FR-8, FR-9, NFR-4 |
| Results | 20 | 30.8% | Clear presentation using tables of data, graphs, visualisations, etc. | FR-4, FR-9, FR-11e |
| Discussion and future work | 15 | 23.1% | Explains/discusses results; aligns with RQ and states progress; reflects on simulation experience and future work. | FR-11f |
| AI use statement | 5 | 7.7% | Model, harness, division of work, and experience with small local model (or rationale for not using AI + prior AI programming experience). | FR-11g, NFR-1, NFR-2 |
| **Total** | **65** | **100.0%** | — | — |

---

## 8. Timeline and Milestones

No calendar dates or submission deadline are given in the specification (see [OQ-1](#12-open-questions)). The spec defines **five sequential stages** over roughly **25 active hours** (excluding overnight evolution runs; spec, pp. 3–9):

| Milestone | Stage (Spec Ref.) | Key Activities | Exit Output / Evidence |
| --- | --- | --- | --- |
| **M1** | Stage 1: Setup & Test Run (pp. 3–5) | Install virtualenv & dependencies; run baseline `run_coevolution.py --population-size 10 --cycles 5`; replay with `realtime.py` / `mjpython`. | Working environment; timestamped `evolution-output/` folder verified in viewer. |
| **M2** | Stage 2: Read the Code (pp. 6–7) | Read `TRANSITION_FROM_WK4.md` and core modules; inspect MJCF XMLs; run `visualise_genome.py` to render an SVG. | Initial lab book notes; rendered brain SVG diagram. |
| **M3** | Stage 3: Initial Experiments (p. 8) | Run varied populations, cycles, mutation rates, and fitness functions; observe robot behavior and evolved brains. | Exploratory run logs & lab book notes identifying areas of interest. |
| **M4** | Stage 4: Research Question & Experiments (p. 8) | Define measurable RQ(s); specify experimental method; execute systematic runs; collect & analyse measurements. | Complete experimental dataset, plots/tables, champion JSONs, and lab book entries. |
| **M5** | Stage 5: Report, Video & Submission (pp. 8–9) | Write 2,000-word PDF report (no AI); record 5-min MP4 video (own voice); package single lab book document. | DEL-1 (MP4), DEL-2 (Lab book), DEL-3 (PDF) ready for submission. |

---

## 9. Technical Approach, Datasets, and Tools

All details below are verified directly against [coursework_specification_v7.pdf](spec/coursework_specification_v7.pdf) and the extracted starter code in [`src/mujoco_football_v2/`](../src/mujoco_football_v2/).

### 9.1 Datasets
- **No external dataset is used.** All evaluation data is generated online by MuJoCo physics rollouts against deterministic or seeded randomised ball-drop fixtures (`TrialLayout` in `run_coevolution.py`).

### 9.2 Software Stack & Dependencies
- **Language:** Python (authors tested 3.12 and 3.14; spec, p. 4).
- **Required packages (unpinned — no `requirements.txt` provided; see [OQ-14](#12-open-questions)):** `mujoco`, `numpy`, `graphviz` (plus OS `dot` executable for SVG/PNG/PDF rendering; `glfw` imported by `realtime.py` via MuJoCo dependency).
- **Optional package referenced by starter README/tests:** `pyvis` (for `brain_to_html.py`, which is **missing** from the archive; see [OQ-6](#12-open-questions)).
- **Environment note:** macOS requires `mjpython` to launch the interactive MuJoCo viewer (spec, p. 5).

### 9.3 Repository Code Architecture ([`src/mujoco_football_v2/`](../src/mujoco_football_v2/))

| File | Responsibility | Key Entry Points / Symbols |
| --- | --- | --- |
| `run_coevolution.py` | Main CLI alternating blue/red co-evolution loop | `build_parser()`, `make_layouts()`, `summarise()`, `save_champions()`, `main()` |
| `simulation.py` | MuJoCo world, sensor encoding, control mapping, match execution, multiprocessing | `Simulation`, `TrialLayout`, `ThreadedSim`, `run_match()`, `evaluate_pair()` |
| `fitness.py` | Student-editable fitness selector (isolated from simulator) | `calculate_fitness()`, `calculate_fitness_follow_ball()` (default), `calculate_fitness_complex()` |
| `metrics.py` | Typed match telemetry contract | `CoevolutionContext`, `AgentRunMetrics`, `MatchStepSample`, `MatchReport` |
| `genome.py` | Graph DNA encoding (`mujoco-football-brain`, v1), validation, JSON I/O, GA operators | `EdgeGene`, `NeuronGene`, `OutputGene`, `Genome`, `crossover()`, `point_mutate()`, `grow_mutate()`, `shrink_mutate()` |
| `network.py` | Synchronous recurrent neural controller phenotype (spec calls this `neural.py`) | `RecurrentNetwork`, `step()`, `_function()` (20 neuron ops) |
| `creature.py` | Fixed-body GA individual & ordered 18-input / 2-output contract | `INPUT_NAMES`, `OUTPUT_NAMES`, `Creature` |
| `population.py` | Roulette parent selection, elitism, survivor retention, generation advance | `Population`, `get_fitness_map()`, `select_parent()`, `next_generation()` |
| `scene.xml` | Arena, oval barrier (32 boxes), two goals, ball, includes both robots | `<include file="blue_robot.xml"/>`, `<include file="red_robot.xml"/>`, `soccer_ball_texture.png` |
| `blue_robot.xml` / `red_robot.xml` | Symmetric two-wheel differential-drive robot definitions (MJCF) | Free joint, chassis, guards, 2 wheel hinges + velocity actuators (`[-20, 20]`), swivel caster |
| `realtime.py` | Interactive/headless replay viewer for saved run folders | `Commands`, `load_pair()`, `main()` |
| `visualise_genome.py` | Graphviz static diagram renderer (`.svg`, `.png`, `.pdf`, `.dot`) | `build_graph()`, `render_graph()`, `resolve_output_path()` |
| `starter.py` | Minimal headless single-pair random evaluation example | `main()` |
| `motor_test.py` | Interactive waveform-motor test utility | — |
| `tests/` | `unittest` suite (7 test modules) | `test_coevolution.py`, `test_creature.py`, `test_genome.py`, `test_population.py`, `test_simulation.py`, `test_visualise_genome.py`, `test_brain_to_html.py` |

### 9.4 Simulation & Physics Parameters (from `scene.xml`, `blue_robot.xml`, `red_robot.xml`, `simulation.py`)
- **Physics timestep:** `0.002 s` (500 Hz), `implicitfast` integrator, gravity `(0, 0, -9.81) m/s²`.
- **Controller rate:** `10 Hz` default (wheel commands held across physics substeps).
- **Arena:** Oval approximation using 32 overlapping barrier boards (`barrier_00`–`barrier_31`); goal posts at `x = ±1.28 m`, `y = ±0.29 m`, crossbar height `0.30 m`, back wall at `x = ±1.47 m`.
- **Football:** Sphere radius `0.048 m`, mass `0.151875 kg`, initial drop position `(0, 0, 0.55) m`, friction `0.75 0.01 0.001`, `solref=".01 .3"`.
- **Robots:** Symmetric blue at `(-0.92, 0, 0.078)` (yaw `0`) and red at `(0.92, 0, 0.078)` (yaw `π`); chassis mass `0.72 kg`, wheel radius `0.038 m`, velocity actuator `kv = 0.75`, `ctrlrange = [-20, 20]`; rear swivel caster.

### 9.5 Controller Interface & Neuron Operations (from `creature.py`, `genome.py`, `network.py`)
- **18 normalised inputs:** `ball_local_{x,y,z}`, `goal_local_{x,y,z}`, `ball_velocity_local_{x,y,z}`, `robot_velocity_local_{x,y,z}`, `robot_yaw_rate`, `left_wheel_speed`, `right_wheel_speed`, `opponent_local_{x,y}`, `opponent_present`.
- **2 outputs:** `left_drive`, `right_drive` (tanh-squashed, clipped to `[-1, 1]`, scaled by `wheel_speed_scale = 20.0`).
- **20 neuron functions (`FUNCTION_INPUTS`):**
  - *Stateless (14):* `sum` (3), `product` (3), `divide` (2), `threshold` (3), `greater_than` (2), `sign` (1), `minimum` (3), `maximum` (3), `absolute` (1), `if` (3), `sine` (1), `cosine` (1), `atan` (1), `sigmoid` (1).
  - *Stateful (6):* `integrate` (1), `differentiate` (1), `smooth` (2), `memory` (2), `oscillate_wave` (2), `oscillate_saw` (2).
- **Important evaluation detail:** Population evaluation runs with `retain_traces=False`, so candidate `MatchReport.trace` is empty inside `calculate_fitness()`. Full controller-rate traces are retained only when replaying saved champions via `evaluate_pair_with_trace()` (`AGENTS.md`).

### 9.6 `run_coevolution.py` CLI Options & Defaults

| Flag | Default | Description |
| --- | --- | --- |
| `--cycles` | `100` | Alternating blue/red evolution cycles |
| `--population-size` | `256` | Controllers per colour |
| `--workers` | `max(1, cpu_count - 1)` | Persistent CPU worker processes |
| `--neurons` / `--max-neurons` | `8` / `32` | Initial and maximum recurrent neurons |
| `--trial-seconds` / `--settle-seconds` | `12.0` / `0.25` | Active trial and pre-drop settling duration |
| `--control-hz` | `10.0` | Controller update frequency |
| `--drop-variants` | `3` | Common ball-drop fixtures per evaluation |
| `--ball-spin` / `--ball-horizontal-speed` | `12.0` / `0.5` | Max initial spin (rad/s) and launch speed (m/s) |
| `--position-scale` / `--velocity-scale` / `--wheel-speed-scale` | `2.0` / `3.0` / `20.0` | Observation/output normalisation scales |
| `--max-velocity` / `--pitch-limit` | `40.0` / `3.0` | Safety abort limits |
| `--no-stop-on-goal` | `False` | Continue trial after a goal |
| `--survival-ratio` / `--no-elitism` | `0.2` / `False` | Parent survival ratio and elitism toggle |
| `--mutation-rate` | `0.1` | Base mutation probability/strength |
| `--node-add-rate` / `--node-remove-rate` | `None` (uses `rate` / `0.5 * rate`) | Structural neuron add/remove rates |
| `--crossover-ratio` / `--recombination-mutation-scale` | `0.5` / `0.5` | Crossover fraction and post-crossover mutation scale |
| `--seed` | `None` | Random seed for reproducibility |
| `--blue-seed-genome` / `--red-seed-genome` | `None` | Optional seed JSON genomes |
| `--output-dir` | `evolution-output/<timestamp>` | Must not already exist |

### 9.7 Saved Run Output Layout
```text
evolution-output/<run>/
├── config.json
├── history.csv
├── initial_red.json
├── blue_champion.json
├── red_champion.json
└── champions/cycle_NNNN/
    ├── blue.json
    ├── red.json
    └── match_report.json
```

### 9.8 Research-Area Themes Mentioned in Specification (pp. 9–10)
For traceability only (student must select and design their own research question without AI assistance per NFR-1):
- Exploring available parameters (population sizes, game lengths, etc.).
- Changing the arena/game design or ball placement.
- Fitness function design (including role-specific fitness using `team`/role in `MatchReport`).
- Robot design (modifying MJCF XMLs, e.g., asymmetric robots).
- Advanced: adding more players.
- Advanced: evolving robot morphology alongside the controller.

---

## 10. Acceptance Criteria and Success Metrics

- **AC-1 (Environment):** Virtual environment installs `mujoco`, `numpy`, and `graphviz` cleanly; baseline test run (`--population-size 10 --cycles 5`) completes and creates the expected `evolution-output/` structure; `realtime.py` (or `mjpython realtime.py`) opens the saved run without error.
- **AC-2 (Visualisation):** `visualise_genome.py` produces a valid diagram file (e.g., SVG) for a saved champion JSON.
- **AC-3 (Research Rigour):** Research question(s) are explicitly stated, grounded in this repository, measurable, and supported by a documented, reproducible experimental method (seeds, configurations, metrics).
- **AC-4 (Results & Analysis):** Results include quantitative tables/graphs and qualitative observations (e.g., robot behaviors, brain diagrams), explicitly linked back to the research question(s) in Discussion & Future Work.
- **AC-5 (Deliverable Completeness):** All three deliverables are produced and conform to format/length/integrity constraints:
  - `DEL-1`: 5-minute MP4 video, own voice.
  - `DEL-2`: Single lab-book document evidencing process across Stages 2–4.
  - `DEL-3`: 2,000-word PDF report with all 7 required sections, written with zero AI assistance.
- **AC-6 (AI Compliance):** AI use statement accurately discloses local model (<=8B active params, <=8GB CPU RAM) and harness usage, or states why AI was not used.

---

## 11. Risks and Assumptions

### Risks
| Risk | Impact | Likelihood | Mitigation |
| --- | --- | --- | --- |
| Long evolution runtimes on laptop CPUs | Delayed experiments or insufficient repetitions | High | Prototype with small populations/cycles/workers; schedule overnight runs for final experiments; record throughput from `history.csv`. |
| Missing `brain_to_html.py` and sample `evolution-output/20261106-153227/...` fixture | Failing unit tests on clean checkout (`test_brain_to_html.py`, `test_visualise_genome.py`) | Certain | Run targeted core tests first; generate a local v1 champion fixture before running `test_visualise_genome.py`; note `brain_to_html.py` absence in [OQ-6](#12-open-questions). |
| Unpinned dependencies (`mujoco`, `numpy`, `graphviz`) | Breaking API changes across installs | Medium | Pin verified versions locally once `.venv` is validated (e.g., via `pip freeze`). |
| Accidental AI policy violation | Academic misconduct / loss of AI-statement or report marks | Medium | Follow NFR-1 to NFR-3 strictly; keep AI logs for the AI use statement; write report and design experiments independently. |
| Missing OS Graphviz binary (`dot`) | `visualise_genome.py` fails to render SVG/PNG/PDF | Medium | Install OS package (`brew install graphviz`, `apt install graphviz`, or `choco install graphviz`). |
| Spec/code mismatches confusing setup | Misinterpreted replay controls or wrong filenames | Medium | Cross-check [Section 12](#12-open-questions) and starter `AGENTS.md`. |

### Assumptions
- The repository is organized on macOS/Linux/Windows with local Python tooling and a graphical desktop for `realtime.py` replay (headless replay is available via `--headless`).
- The supplied PDF (`coursework_specification_v7.pdf`) and zip (`_f29a02abf63e4be491a859c84c17f21a_mujoco_football_v2.zip`) are the authoritative current versions for this coursework cohort.
- Generated `evolution-output/` runs are local artifacts and should remain untracked in Git.

---

## 12. Open Questions

The following ambiguities, missing details, and verified discrepancies between the specification and starter archive require confirmation from the module team or student before final submission:

1. **OQ-1 — Submission Deadline & Milestones:** The specification contains no due date, milestone dates, or timezone for submission.
2. **OQ-2 — Exact Submission Mechanics & Formatting Rules:** Missing details on submission portal/filenames, report typography (font, margins, citation style), whether references/tables/captions/AI statement count toward the 2,000-word limit, and video resolution/file-size/tolerance limits.
3. **OQ-3 — Rubric Scaling & Band Descriptors:** The marking table sums to **65 points** (spec, p. 11) without specifying how it maps to the module grade (e.g., percentage weighting) or providing grade-band descriptors for each criterion.
4. **OQ-4 — Stale Filename `neural.py`:** Spec p. 7 instructs students to inspect `neural.py`, whereas the starter archive implements `RecurrentNetwork` in [`network.py`](../src/mujoco_football_v2/network.py) (confirmed in `AGENTS.md`).
5. **OQ-5 — Replay Keyboard Controls Mismatch:** Spec p. 5 states Left/Right arrow keys step through cycles/generations. In [`realtime.py`](../src/mujoco_football_v2/realtime.py) (lines 33–45), **Up/Down** steps through cycles, **Left/Right** steps through saved ball-drop layouts, **Space/F9** pauses, **F8** resets, and **F10** quits.
6. **OQ-6 — Missing `brain_to_html.py`:** [`src/mujoco_football_v2/README.md`](../src/mujoco_football_v2/README.md) documents `brain_to_html.py` and [`tests/test_brain_to_html.py`](../src/mujoco_football_v2/tests/test_brain_to_html.py) imports `from brain_to_html import ...`, but the file is **not present** in the supplied zip archive.
7. **OQ-7 — Missing Test Fixture in Clean Checkout:** Both `tests/test_brain_to_html.py` and `tests/test_visualise_genome.py` load `evolution-output/20261106-153227/champions/cycle_0044/blue.json`, which is absent from the zip archive (noted in `AGENTS.md`).
8. **OQ-8 — Permissible Local Model List Ambiguity:** Spec p. 2 requires *"a maximum of 8b active parameters"* and *"does not exceed 8GB of active RAM"*, yet lists `prism-ml/bonsai-27b` alongside `google/gemma-4-e4b` while prohibiting `Qwen 3.8 27b`. Confirm whether `prism-ml/bonsai-27b` is permitted due to active-parameter/quantization/RAM characteristics or is a specification error.
9. **OQ-9 — Spec Reference Naming in `AGENTS.md`:** Starter [`AGENTS.md`](../src/mujoco_football_v2/AGENTS.md) directs readers to `coursework_specification.md`, whereas the provided document is [`coursework_specification_v7.pdf`](spec/coursework_specification_v7.pdf).
10. **OQ-10 — Compute & Experimental Rigour Expectations:** No minimum hardware baseline, target number of evolutionary cycles/seeds, or statistical significance requirements are specified (beyond "~25 hours" active effort excluding overnight runs, spec, p. 8).
11. **OQ-11 — Starter README Environment Path:** [`src/mujoco_football_v2/README.md`](../src/mujoco_football_v2/README.md) instructs `source ~/Python/creatures/bin/activate` and `cd mujoco-football-coevolution`, whereas the spec recommends `.venv` and the zip extracts to `mujoco_football_v2/`.
12. **OQ-12 — Scope of "No AI Tools" for Report Writing:** Clarify whether non-generative editing aids (basic spellcheck, grammar check, LaTeX/citation managers) are allowed when writing the 2,000-word report.
13. **OQ-13 — Multiple Research Questions Word Count:** Spec p. 2 refers to *"a research question"* (singular), while p. 8 allows *"multiple research questions"* — confirm whether multiple questions share the same 2,000-word PDF limit.
14. **OQ-14 — Unpinned Dependency Versions:** No `requirements.txt` or `pyproject.toml` is supplied in the zip archive; exact tested versions of `mujoco`, `numpy`, and `graphviz` are not specified.
15. **OQ-15 — Truncated Line in `TRANSITION_FROM_WK4.md`:** [`src/mujoco_football_v2/TRANSITION_FROM_WK4.md`](../src/mujoco_football_v2/TRANSITION_FROM_WK4.md) ends a paragraph mid-sentence (`"In fact, "`), indicating a minor editing omission in the starter docs.
16. **OQ-16 — Role Field Naming in `MatchReport`:** Spec p. 9 mentions differentiating teams via *"the team field in the MatchReport"*; in [`metrics.py`](../src/mujoco_football_v2/metrics.py), `AgentRunMetrics` uses `role` (`"blue"` or `"red"`) and `MatchReport.agent(role)` selects it.
