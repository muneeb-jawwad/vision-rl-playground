# RL Playground — Tabular Reinforcement Learning Lab

An interactive full-stack reinforcement learning project where you can **pick an environment, pick an algorithm, tune the hyperparameters and watch it learn**.

Every algorithm and every environment is implemented **from scratch with NumPy** (no Gym, no Stable-Baselines, no RL library). The frontend is plain HTML/CSS/JavaScript with a custom canvas charting engine, so the whole project only needs Flask and NumPy.

---

## Features

- **7 algorithms** covered from the course: Q-Learning, SARSA, TD(0), Monte Carlo, Value Iteration (MDP), Policy Iteration (MDP) and MRP evaluation.
- **4 environments**: Grid World 4x4, Grid World 5x5, Frozen Lake (stochastic) and the classic 5-state Random Walk.
- **Automatic compatibility**: the UI only shows environments that make sense for the selected algorithm (control vs. prediction vs. model-based planning).
- **Rich visual results**:
  - learning curves / convergence curves (log scale for value iteration),
  - grid heat-map of state values,
  - greedy policy arrows drawn on the grid,
  - the learned greedy path highlighted on the grid,
  - estimated vs exact state-value bar chart,
  - an animated state-value chain for the random walk,
  - summary metric cards and an “insights” panel.
- **Backend API** with metadata and a single training endpoint.
- **Deep links**: `/?algo=q_learning&env=gridworld_5x5&run=1` auto-runs an experiment.

---

## Algorithms

| Algorithm | Family | Type | Update / idea |
|---|---|---|---|
| Q-Learning | Temporal Difference | Control (off-policy) | `Q(S,A) ← Q(S,A) + α[R + γ maxₐ Q(S',a) − Q(S,A)]` |
| SARSA | Temporal Difference | Control (on-policy) | `Q(S,A) ← Q(S,A) + α[R + γ Q(S',A') − Q(S,A)]` |
| TD(0) | Temporal Difference | Prediction | `V(S) ← V(S) + α[R + γ V(S') − V(S)]` |
| Monte Carlo | Monte Carlo | Prediction | average of first-visit complete returns |
| Value Iteration | MDP | Planning | `Vₖ₊₁(s) = maxₐ Σ p(s',r\|s,a)[r + γ Vₖ(s')]` |
| Policy Iteration | MDP | Planning | evaluation ↔ greedy improvement until stable |
| MRP Evaluation | Markov Reward Process | Evaluation | `V(s) = R(s) + γ Σ P(s'\|s) V(s')` |

MDP algorithms use the full known transition model, while TD/MC learn from sampled episodes. That contrast is exactly what makes the project useful for explaining the difference between **model-based** and **model-free** RL.

---

## Environments

| Environment | Type | Used by | Notes |
|---|---|---|---|
| Grid World 4x4 | Deterministic | Q-Learning, SARSA, VI, PI | walls, step cost `-1`, goal `+10` |
| Grid World 5x5 | Deterministic | Q-Learning, SARSA, VI, PI | larger maze, same rewards |
| Frozen Lake 4x4 | Stochastic | Q-Learning, SARSA, VI, PI | actions slip 10%, holes end the episode |
| Random Walk (5 states) | Markov chain | TD(0), Monte Carlo, MRP | classic random walk, exact values available for comparison |

The Random Walk has **known exact values**, so TD(0), Monte Carlo and MRP results can be compared against the ground truth (RMSE is shown in the UI).

---

## Project structure

```
rl project/
├── app.py                  # Flask server + API
├── requirements.txt
├── run.bat                 # one-click Windows launcher
├── smoke_test.py           # end-to-end sanity tests
├── README.md
├── rl_engine/
│   ├── __init__.py
│   ├── environments.py     # GridEnv, RandomWalk, transition model, sampling
│   ├── algorithms.py       # all 7 algorithms + metrics + chart payloads
│   └── registry.py         # metadata, compatibility matrix, run() dispatcher
└── static/
    ├── index.html
    ├── css/styles.css
    └── js/
        ├── charts.js       # dependency-free canvas line & bar charts
        └── app.js          # UI state, API calls, grid/chain rendering
```

---

## How to run

### Windows (recommended)

```bat
run.bat
```

Then open **http://127.0.0.1:5000**.

### Manual

```bash
python -m pip install -r requirements.txt
python app.py
```

`python project.py` works too (it is a thin launcher for the same app).

### Verify everything works

```bash
python smoke_test.py
```

---

## How to use the UI

1. **Pick an algorithm** from the left panel.
2. **Pick a compatible environment** (the list updates automatically).
3. Adjust hyperparameters such as `α`, `γ`, `ε`, episodes, etc.
4. Click **Run Experiment**.
5. Read the results:
   - metric cards give the headline numbers,
   - the chart shows the learning/convergence curve,
   - the grid shows state values (color) and the greedy policy (arrows),
   - the path shows what the greedy policy actually does from the start,
   - for the random walk, bars compare the estimate with the exact value.

---

## API

### `GET /api/meta`

Returns algorithms, parameter schemas, environments and the compatibility matrix. The frontend is fully data-driven from this response.

### `POST /api/run`

```json
{
  "algorithm": "q_learning",
  "environment": "gridworld_5x5",
  "params": { "episodes": 1500, "alpha": 0.1, "gamma": 0.95, "epsilon": 0.2 }
}
```

Response:

```json
{
  "ok": true,
  "result": {
    "kind": "grid",
    "values": [[...]],
    "policy": [["↑", "→", ...]],
    "summary": [{ "label": "Success rate", "value": "100.0%" }, ...],
    "chart": { "type": "line", "series": [...] },
    "environment_meta": { ... },
    "algorithm_meta": { ... },
    "notes": ["..."]
  }
}
```

PowerShell example:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:5000/api/run `
  -ContentType "application/json" `
  -Body '{"algorithm":"sarsa","environment":"frozenlake_4x4","params":{"episodes":2000}}'
```

### `GET /api/health`

Simple health check.

---

## Adding a new environment or algorithm

- **New environment**: add a factory branch in `rl_engine/registry.py::make_env` and an entry in `ENVIRONMENTS`. If it is a grid, subclass/reuse `GridEnv`; if it is a chain, reuse `RandomWalk`.
- **New algorithm**: write a function in `rl_engine/algorithms.py` that returns a dict with `summary`, `chart`, and either `values`/`policy` (grid) or `chain` (chain). Register it in `ALGORITHMS` and `RUNNERS` in `registry.py`. The frontend needs no changes because it renders from the payload.

---

## Notes for the presentation (viva points)

- **Model-based vs model-free**: MDP value/policy iteration use the transition model; Q-learning, SARSA, TD(0) and Monte Carlo learn from experience only.
- **On-policy vs off-policy**: SARSA uses the next action actually taken; Q-learning uses the greedy `max` target.
- **Bootstrapping vs sampling**: TD bootstraps from current estimates, Monte Carlo waits for the full return.
- **MDP vs MRP vs Markov chain**: MDP has actions and rewards, MRP has rewards but no actions, a plain Markov chain has neither.
- **Exploration vs exploitation**: epsilon-greedy with decay is implemented and its effect is visible in the learning curve.
- All algorithms were written by hand (Bellman backups, episode loops, model sampling) instead of calling a library, which is the main technical contribution.

---

## Troubleshooting

- **Port already in use**: set another port, e.g. `set PORT=5050` then `python app.py`.
- **`ModuleNotFoundError: flask`**: run `python -m pip install -r requirements.txt`.
- **Blank results**: open the browser dev console; make sure the Flask server is still running at `127.0.0.1:5000`.

---

Built with Flask, NumPy and vanilla JavaScript. No external RL or chart libraries.
