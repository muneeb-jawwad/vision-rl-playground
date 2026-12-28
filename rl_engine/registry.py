import numpy as np

from . import algorithms
from .environments import GridEnv, ImagePuzzleEnv


def _param(key, label, default, min_value, max_value, step, kind="number", help_text=""):
    return {
        "key": key,
        "label": label,
        "default": default,
        "min": min_value,
        "max": max_value,
        "step": step,
        "type": kind,
        "help": help_text,
    }


def make_env(env_id, env_config=None):
    cfg = env_config or {}
    if env_id == "vision_maze":
        grid = cfg.get("grid")
        if not grid or not isinstance(grid, list):
            grid = [
                "S....",
                ".H.H.",
                ".....",
                ".H...",
                "....G",
            ]
        return GridEnv(
            grid,
            slip=0.0,
            step_reward=-1.0,
            goal_reward=10.0,
            hole_reward=-10.0,
        )
    if env_id == "image_puzzle":
        rows = int(cfg.get("rows", 2))
        cols = int(cfg.get("cols", 3))
        if rows * cols not in (4, 6, 9):
            rows, cols = 2, 3
        scramble_steps = max(1, min(15, int(cfg.get("scramble_steps", 6))))
        start_board = cfg.get("start_board")
        return ImagePuzzleEnv(rows=rows, cols=cols, start_board=start_board, scramble_steps=scramble_steps)
    raise ValueError(f"Unknown environment: {env_id}")


ENVIRONMENTS = {
    "vision_maze": {
        "name": "Photo Obstacle Maze (YOLO)",
        "family": "Vision-to-RL maze",
        "description": "Take a photo; YOLOv8 detects real-world obstacles/holes and RL learns a collision-free path.",
        "algorithms": ["q_learning", "sarsa", "value_iteration", "policy_iteration"],
    },
    "image_puzzle": {
        "name": "Camera / Image Puzzle",
        "family": "Interactive vision puzzle",
        "description": "Capture a photo or upload an image, split & scramble it into tiles, and watch the RL agent restore it.",
        "algorithms": ["q_learning", "sarsa", "value_iteration", "policy_iteration"],
    },
}


ALGORITHMS = {
    "q_learning": {
        "name": "Q-Learning",
        "family": "Temporal Difference (control)",
        "tag": "Off-policy TD control",
        "description": "Learns the optimal action-value function directly while exploring with an epsilon-greedy policy.",
        "formula": "Q(S,A) \u2190 Q(S,A) + \u03b1 [ R + \u03b3 max\u2090 Q(S',a) \u2212 Q(S,A) ]",
        "envs": ["vision_maze", "image_puzzle"],
        "params": [
            _param("episodes", "Episodes", 1500, 50, 20000, 50, "int"),
            _param("alpha", "Learning rate \u03b1", 0.1, 0.001, 1.0, 0.01),
            _param("gamma", "Discount \u03b3", 0.95, 0.0, 0.999, 0.01),
            _param("epsilon", "Initial \u03b5", 0.2, 0.0, 1.0, 0.01),
            _param("epsilon_decay", "\u03b5 decay", 0.995, 0.9, 1.0, 0.001),
            _param("min_epsilon", "Min \u03b5", 0.01, 0.0, 0.5, 0.01),
        ],
    },
    "sarsa": {
        "name": "SARSA",
        "family": "Temporal Difference (control)",
        "tag": "On-policy TD control",
        "description": "On-policy control that updates Q using the action actually taken next, learning safer paths.",
        "formula": "Q(S,A) \u2190 Q(S,A) + \u03b1 [ R + \u03b3 Q(S',A') \u2212 Q(S,A) ]",
        "envs": ["vision_maze", "image_puzzle"],
        "params": [
            _param("episodes", "Episodes", 1500, 50, 20000, 50, "int"),
            _param("alpha", "Learning rate \u03b1", 0.1, 0.001, 1.0, 0.01),
            _param("gamma", "Discount \u03b3", 0.95, 0.0, 0.999, 0.01),
            _param("epsilon", "Initial \u03b5", 0.2, 0.0, 1.0, 0.01),
            _param("epsilon_decay", "\u03b5 decay", 0.995, 0.9, 1.0, 0.001),
            _param("min_epsilon", "Min \u03b5", 0.01, 0.0, 0.5, 0.01),
        ],
    },
    "value_iteration": {
        "name": "Value Iteration",
        "family": "MDP (model-based planning)",
        "tag": "Bellman optimality",
        "description": "Computes optimal values for a known MDP by repeatedly applying the Bellman optimality backup.",
        "formula": "V\u2096\u208a\u2081(s) = max\u2090 \u03a3 p(s',r|s,a)[ r + \u03b3 V\u2096(s') ]",
        "envs": ["vision_maze", "image_puzzle"],
        "params": [
            _param("gamma", "Discount \u03b3", 0.9, 0.0, 0.999, 0.01),
            _param("theta", "Convergence \u03b8", 0.0001, 0.000001, 0.1, 0.00001),
            _param("max_iter", "Max iterations", 1000, 10, 5000, 10, "int"),
        ],
    },
    "policy_iteration": {
        "name": "Policy Iteration",
        "family": "MDP (model-based planning)",
        "tag": "Evaluate + improve",
        "description": "Alternates policy evaluation and greedy improvement until the policy becomes stable.",
        "formula": "\u03c0' = greedy(V\u03c0) until \u03c0' = \u03c0",
        "envs": ["vision_maze", "image_puzzle"],
        "params": [
            _param("gamma", "Discount \u03b3", 0.9, 0.0, 0.999, 0.01),
            _param("theta", "Eval tolerance \u03b8", 0.000001, 0.0000001, 0.01, 0.000001),
            _param("max_iter", "Max sweeps", 100, 1, 1000, 1, "int"),
        ],
    },
}


RUNNERS = {
    "q_learning": algorithms.q_learning,
    "sarsa": algorithms.sarsa,
    "value_iteration": algorithms.value_iteration,
    "policy_iteration": algorithms.policy_iteration,
}


def meta():
    algorithm_list = []
    for algo_id, info in ALGORITHMS.items():
        algorithm_list.append({
            "id": algo_id,
            "name": info["name"],
            "family": info["family"],
            "tag": info["tag"],
            "description": info["description"],
            "formula": info["formula"],
            "envs": info["envs"],
            "params": info["params"],
        })
    environment_list = []
    for env_id, info in ENVIRONMENTS.items():
        environment_list.append({
            "id": env_id,
            "name": info["name"],
            "family": info["family"],
            "description": info["description"],
            "algorithms": info["algorithms"],
        })
    return {"algorithms": algorithm_list, "environments": environment_list}


def _to_python(value):
    if isinstance(value, dict):
        return {str(k): _to_python(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_python(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.ndarray):
        return _to_python(value.tolist())
    return value


def run(algorithm, environment, params, env_config=None):
    if algorithm not in ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm}")
    if environment not in ENVIRONMENTS:
        raise ValueError(f"Unknown environment: {environment}")
    info = ALGORITHMS[algorithm]
    if environment not in info["envs"]:
        raise ValueError(f"{info['name']} is not compatible with {environment}")
    raw = params or {}
    safe = {}
    for spec in info["params"]:
        key = spec["key"]
        default = spec["default"]
        if key in raw:
            try:
                value = int(float(raw[key])) if spec["type"] == "int" else float(raw[key])
            except (TypeError, ValueError):
                value = default
        else:
            value = default
        value = max(spec["min"], min(spec["max"], value))
        safe[key] = value
    env = make_env(environment, env_config=env_config)
    result = RUNNERS[algorithm](env, safe)
    result["algorithm_meta"] = {
        "id": algorithm,
        "name": info["name"],
        "family": info["family"],
        "tag": info["tag"],
        "description": info["description"],
        "formula": info["formula"],
    }
    result["environment_meta"] = dict(env.meta(), name=ENVIRONMENTS[environment]["name"])
    return _to_python(result)
