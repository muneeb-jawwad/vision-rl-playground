import math
import random

import numpy as np


NEG_INF = -float("inf")


def moving_average(values, window):
    out = []
    queue = []
    acc = 0.0
    for v in values:
        queue.append(v)
        acc += v
        if len(queue) > window:
            acc -= queue.pop(0)
        out.append(acc / len(queue))
    return out


def downsample(seq, limit=300):
    seq = list(seq)
    if len(seq) <= limit:
        return seq
    stride = len(seq) / float(limit)
    return [seq[min(len(seq) - 1, int(i * stride))] for i in range(limit)]


def _round_list(seq, digits=4):
    return [round(float(x), digits) for x in seq]


def _line_chart(title, x_label, y_label, series, log_y=False, x_max=None):
    return {
        "type": "line",
        "title": title,
        "xLabel": x_label,
        "yLabel": y_label,
        "series": series,
        "logY": log_y,
        "xMax": x_max,
    }


def _bars(title, labels, series):
    return {"title": title, "labels": labels, "series": series}


def _summary(items):
    return [{"label": label, "value": value} for label, value in items]


def _chain_result(env, values, true_values, summary, chart, bars, notes):
    chain = [0.0] + [round(float(v), 4) for v in values] + [0.0]
    truth = [0.0] + [round(float(v), 4) for v in true_values] + [0.0]
    return {
        "kind": "chain",
        "chain": {
            "labels": env.labels,
            "values": chain,
            "true_values": truth,
            "start": env.start,
            "terminals": {"left": 0, "right": env.n_states - 1},
        },
        "summary": summary,
        "chart": chart,
        "bars": bars,
        "notes": notes,
    }


ACTION_NAMES = ["up", "right", "down", "left"]
ACTION_ARROWS = ["\u2191", "\u2192", "\u2193", "\u2190"]


def _is_puzzle(env):
    return hasattr(env, "board_for_state")


def _state_repr(env, s):
    if _is_puzzle(env):
        return {"board": env.board_for_state(s)}
    return {"pos": list(env.rc(s))}


def _action_q_from_v(env, V, s, gamma):
    qs = []
    for a in range(4):
        q = sum(p * (r + gamma * V[ns]) for p, ns, r, done in env.model[s][a])
        qs.append(float(q))
    return qs


def _solve_trace_from_policy(env, policy, V=None, Q=None, gamma=0.95):
    max_steps = max(250, env.n_states) if _is_puzzle(env) else env.rows * env.cols * 4
    s = env.start
    trace = []
    reached = False
    for step in range(1, max_steps + 1):
        a = int(policy[s])
        qs = [round(float(x), 3) for x in (Q[s] if Q is not None else _action_q_from_v(env, V, s, gamma))]
        ns, r, done = env.sample_step(s, a)
        next_best = 0.0 if done else float(np.max(Q[ns]) if Q is not None else V[ns])
        target = float(r) if done else float(r) + gamma * next_best
        q_val = qs[a]
        td_err = target - q_val
        arrow = ACTION_ARROWS[a]
        trace.append({
            "phase": "solve",
            "episode": "Greedy Solve",
            "step": step,
            "state": _state_repr(env, s),
            "next_state": _state_repr(env, ns),
            "action": ACTION_NAMES[a],
            "arrow": arrow,
            "reward": round(float(r), 3),
            "done": bool(done),
            "mode": "greedy",
            "q_values": qs,
            "q_before": round(q_val, 3),
            "q_after": round(q_val, 3),
            "td_target": round(target, 3),
            "td_error": round(td_err, 3),
            "formula_eval": f"\u03c0*(S) = {arrow} ({ACTION_NAMES[a]})  |  Q(S,{arrow}) = {q_val:.3f}  |  R = {r:+.1f}  |  Target = {target:.3f}",
        })
        s = ns
        if done:
            reached = s in env.goals
            break
    return trace, reached


def value_iteration(env, params):
    gamma = float(params.get("gamma", 0.9))
    theta = float(params.get("theta", 1e-4))
    max_iter = int(params.get("max_iter", 1000))
    V = np.zeros(env.n_states)
    convergence = []
    iterations = 0
    for it in range(max_iter):
        delta = 0.0
        newV = V.copy()
        for s in env.valid_states:
            if s in env.terminal:
                newV[s] = 0.0
                continue
            best = NEG_INF
            for a in range(4):
                q = 0.0
                for p, ns, r, done in env.model[s][a]:
                    q += p * (r + gamma * V[ns])
                if q > best:
                    best = q
            newV[s] = best
            delta = max(delta, abs(newV[s] - V[s]))
        V = newV
        convergence.append(float(delta))
        iterations = it + 1
        if delta < theta:
            break
    policy = np.zeros(env.n_states, dtype=int)
    for s in env.valid_states:
        if s in env.terminal:
            continue
        best = NEG_INF
        best_a = 0
        for a in range(4):
            q = sum(p * (r + gamma * V[ns]) for p, ns, r, done in env.model[s][a])
            if q > best:
                best = q
                best_a = a
        policy[s] = best_a
    nonterm = [s for s in env.valid_states if s not in env.terminal]
    gap = max(float(V[s]) for s in nonterm) - min(float(V[s]) for s in nonterm)
    solve_trace, reached = _solve_trace_from_policy(env, policy, V=V, gamma=gamma)
    kind = "puzzle" if _is_puzzle(env) else "grid"
    result = {
        "kind": kind,
        "values": env.grid_values(V),
        "policy": env.grid_policy(policy),
        "solve_trace": solve_trace,
        "train_trace": [],
        "reached_goal": reached,
        "summary": _summary([
            ("Iterations", str(iterations)),
            ("Final max \u0394V", f"{convergence[-1]:.2e}" if convergence else "0"),
            ("Discount \u03b3", f"{gamma:g}"),
            ("Solve steps", str(len(solve_trace)) if reached else "—"),
            ("Reachable states", str(len(env.valid_states))),
        ]),
        "chart": _line_chart(
            "Value iteration convergence",
            "Iteration",
            "max |\u0394V|",
            [{"name": "max \u0394V", "color": "#38bdf8", "data": _round_list(downsample(convergence), 8)}],
            log_y=True,
            x_max=max(1, len(convergence) - 1),
        ),
        "notes": [
            "Solves the Bellman optimality equation over the full MDP model.",
            "The policy is extracted greedily from the converged value function.",
            f"Value range across reachable states: {gap:.3f}",
        ],
    }
    if kind == "grid":
        result["path"] = [[list(env.rc(env.start))]] if not solve_trace else [solve_trace[0]["state"]["pos"]] + [step["next_state"]["pos"] for step in solve_trace]
    return result


def policy_iteration(env, params):
    gamma = float(params.get("gamma", 0.9))
    theta = float(params.get("theta", 1e-6))
    max_iter = int(params.get("max_iter", 100))
    V = np.zeros(env.n_states)
    policy = np.zeros(env.n_states, dtype=int)
    changes = []
    iterations = 0
    for it in range(max_iter):
        eval_steps = 0
        while True:
            delta = 0.0
            newV = V.copy()
            for s in env.valid_states:
                if s in env.terminal:
                    newV[s] = 0.0
                    continue
                a = int(policy[s])
                val = sum(p * (r + gamma * V[ns]) for p, ns, r, done in env.model[s][a])
                newV[s] = val
                delta = max(delta, abs(val - V[s]))
            V = newV
            eval_steps += 1
            if delta < theta or eval_steps >= 2000:
                break
        stable = True
        changed = 0
        for s in env.valid_states:
            if s in env.terminal:
                continue
            best = NEG_INF
            best_a = int(policy[s])
            for a in range(4):
                q = sum(p * (r + gamma * V[ns]) for p, ns, r, done in env.model[s][a])
                if q > best:
                    best = q
                    best_a = a
            if best_a != int(policy[s]):
                policy[s] = best_a
                stable = False
                changed += 1
        changes.append(changed)
        iterations = it + 1
        if stable:
            break
    eval_guard = 0
    while eval_guard < 5000:
        delta = 0.0
        newV = V.copy()
        for s in env.valid_states:
            if s in env.terminal:
                newV[s] = 0.0
                continue
            a = int(policy[s])
            val = sum(p * (r + gamma * V[ns]) for p, ns, r, done in env.model[s][a])
            newV[s] = val
            delta = max(delta, abs(val - V[s]))
        V = newV
        eval_guard += 1
        if delta < theta:
            break
    nonterm = [s for s in env.valid_states if s not in env.terminal]
    best_val = max(float(V[s]) for s in nonterm)
    solve_trace, reached = _solve_trace_from_policy(env, policy, V=V, gamma=gamma)
    kind = "puzzle" if _is_puzzle(env) else "grid"
    result = {
        "kind": kind,
        "values": env.grid_values(V),
        "policy": env.grid_policy(policy),
        "solve_trace": solve_trace,
        "train_trace": [],
        "reached_goal": reached,
        "summary": _summary([
            ("Policy sweeps", str(iterations)),
            ("Best state value", f"{best_val:.3f}"),
            ("Discount \u03b3", f"{gamma:g}"),
            ("Solve steps", str(len(solve_trace)) if reached else "—"),
            ("Policy changes", ", ".join(str(c) for c in changes)),
        ]),
        "chart": _line_chart(
            "Policy improvement per sweep",
            "Sweep",
            "States whose action changed",
            [{"name": "Changed actions", "color": "#a78bfa", "data": changes}],
            log_y=False,
            x_max=max(1, len(changes) - 1),
        ),
        "notes": [
            "Alternates exact policy evaluation with greedy policy improvement.",
            "Stops when a full sweep leaves the policy unchanged (optimal).",
        ],
    }
    if kind == "grid":
        result["path"] = [[list(env.rc(env.start))]] if not solve_trace else [solve_trace[0]["state"]["pos"]] + [step["next_state"]["pos"] for step in solve_trace]
    return result


def mrp_evaluation(env, params):
    gamma = float(params.get("gamma", 1.0))
    theta = float(params.get("theta", 1e-6))
    max_iter = int(params.get("max_iter", 2000))
    P, R = env.mrp()
    V = np.zeros(env.n_nonterminal)
    convergence = []
    iterations = 0
    for it in range(max_iter):
        newV = R + gamma * P.dot(V)
        delta = float(np.max(np.abs(newV - V)))
        V = newV
        convergence.append(delta)
        iterations = it + 1
        if delta < theta:
            break
    true = env.true_values(gamma)
    rmse = float(np.sqrt(np.mean((V - true) ** 2)))
    summary = _summary([
        ("Iterations", str(iterations)),
        ("Final \u0394R", f"{convergence[-1]:.2e}" if convergence else "0"),
        ("RMSE vs exact", f"{rmse:.4f}"),
        ("Discount \u03b3", f"{gamma:g}"),
    ])
    chart = _line_chart(
        "MRP value iteration convergence",
        "Iteration",
        "max |\u0394V|",
        [{"name": "max \u0394V", "color": "#f59e0b", "data": _round_list(downsample(convergence), 8)}],
        log_y=True,
        x_max=max(1, len(convergence) - 1),
    )
    labels = env.labels[1:-1]
    bars = _bars(
        "Estimated vs exact state values",
        labels,
        [
            {"name": "Estimated", "color": "#38bdf8", "data": _round_list(V)},
            {"name": "Exact", "color": "#f59e0b", "data": _round_list(true)},
        ],
    )
    notes = [
        "MRP has no actions: it evaluates a fixed Markov reward process.",
        "Bellman expectation equation: V(s) = R(s) + \u03b3 \u03a3 P(s'|s) V(s').",
    ]
    return _chain_result(env, V, true, summary, chart, bars, notes)


def td0(env, params):
    alpha = float(params.get("alpha", 0.1))
    gamma = float(params.get("gamma", 1.0))
    episodes = int(params.get("episodes", 800))
    V = np.zeros(env.n_states)
    true = env.true_values(gamma)
    rmse_curve = []
    sample = [env.start]
    for ep in range(episodes):
        s = env.start
        while True:
            ns, r, done = env.step(s)
            td_error = r + gamma * V[ns] - V[s]
            V[s] += alpha * td_error
            s = ns
            if ep == 0:
                sample.append(s)
            if done:
                break
        rmse_curve.append(float(np.sqrt(np.mean((V[1:6] - true) ** 2))))
    summary = _summary([
        ("Episodes", str(episodes)),
        ("Final RMSE", f"{rmse_curve[-1]:.4f}" if rmse_curve else "0"),
        ("Step size \u03b1", f"{alpha:g}"),
        ("Discount \u03b3", f"{gamma:g}"),
    ])
    chart = _line_chart(
        "TD(0) error vs exact values",
        "Episode",
        "RMSE across states A\u2013E",
        [{"name": "RMSE", "color": "#22d3ee", "data": _round_list(downsample(rmse_curve), 6)}],
        x_max=max(1, episodes - 1),
    )
    labels = env.labels[1:-1]
    bars = _bars(
        "Learned vs exact state values",
        labels,
        [
            {"name": "TD(0) estimate", "color": "#38bdf8", "data": _round_list(V[1:6])},
            {"name": "Exact", "color": "#f59e0b", "data": _round_list(true)},
        ],
    )
    notes = [
        "TD(0) bootstraps from the current value estimate after every step.",
        "Update: V(S) \u2190 V(S) + \u03b1 [R + \u03b3 V(S') \u2212 V(S)].",
        "Sample first episode: " + " \u2192 ".join(env.labels[s] for s in sample),
    ]
    return _chain_result(env, V[1:6], true, summary, chart, bars, notes)


def monte_carlo(env, params):
    gamma = float(params.get("gamma", 1.0))
    episodes = int(params.get("episodes", 1000))
    n = env.n_states
    returns_sum = np.zeros(n)
    counts = np.zeros(n)
    V = np.zeros(n)
    true = env.true_values(gamma)
    rmse_curve = []
    sample = [env.start]
    for ep in range(episodes):
        s = env.start
        trajectory = []
        while True:
            ns, r, done = env.step(s)
            trajectory.append((s, r))
            if ep == 0:
                sample.append(ns)
            s = ns
            if done:
                break
        first = {}
        for t, (st, _) in enumerate(trajectory):
            if st not in first:
                first[st] = t
        G = 0.0
        for t in range(len(trajectory) - 1, -1, -1):
            st, rw = trajectory[t]
            G = rw + gamma * G
            if first[st] == t:
                returns_sum[st] += G
                counts[st] += 1
        for st in range(1, 6):
            if counts[st] > 0:
                V[st] = returns_sum[st] / counts[st]
        rmse_curve.append(float(np.sqrt(np.mean((V[1:6] - true) ** 2))))
    summary = _summary([
        ("Episodes", str(episodes)),
        ("Final RMSE", f"{rmse_curve[-1]:.4f}" if rmse_curve else "0"),
        ("Estimator", "First-visit MC"),
        ("Discount \u03b3", f"{gamma:g}"),
    ])
    chart = _line_chart(
        "Monte Carlo error vs exact values",
        "Episode",
        "RMSE across states A\u2013E",
        [{"name": "RMSE", "color": "#f472b6", "data": _round_list(downsample(rmse_curve), 6)}],
        x_max=max(1, episodes - 1),
    )
    labels = env.labels[1:-1]
    bars = _bars(
        "Monte Carlo vs exact state values",
        labels,
        [
            {"name": "MC estimate", "color": "#38bdf8", "data": _round_list(V[1:6])},
            {"name": "Exact", "color": "#f59e0b", "data": _round_list(true)},
        ],
    )
    notes = [
        "Monte Carlo averages complete returns after each episode (no bootstrapping).",
        "First-visit: each state is averaged once per episode, the first time it appears.",
        "Sample first episode: " + " \u2192 ".join(env.labels[s] for s in sample),
    ]
    return _chain_result(env, V[1:6], true, summary, chart, bars, notes)


def argmax_random(q):
    best = np.max(q)
    idx = np.flatnonzero(q == best)
    return int(random.choice(idx))


def epsilon_greedy(Q, s, eps):
    if random.random() < eps:
        return random.randrange(4)
    return argmax_random(Q[s])


def _choose_action(Q, s, eps):
    if random.random() < eps:
        return random.randrange(4), "explore"
    return argmax_random(Q[s]), "exploit"


def evaluate_policy(env, Q, episodes=100):
    max_steps = max(40, env.rows * env.cols * 6) if _is_puzzle(env) else env.rows * env.cols * 4
    successes = 0
    steps_total = 0
    steps_success = 0
    for _ in range(episodes):
        s = env.start
        steps = 0
        while True:
            a = int(np.argmax(Q[s]))
            ns, r, done = env.sample_step(s, a)
            steps += 1
            s = ns
            if done or steps >= max_steps:
                break
        steps_total += steps
        if s in env.goals:
            successes += 1
            steps_success += steps
    success_rate = successes / float(episodes)
    avg_steps = steps_total / float(episodes)
    avg_steps_success = steps_success / float(successes) if successes else 0.0
    return {
        "success_rate": round(success_rate, 4),
        "avg_steps": round(avg_steps, 2),
        "avg_steps_success": round(avg_steps_success, 2),
    }


def greedy_path(env, Q):
    if _is_puzzle(env):
        return {"path": [], "reached_goal": False}
    max_steps = env.rows * env.cols * 4
    s = env.start
    path = [list(env.rc(s))]
    reached = False
    for _ in range(max_steps):
        a = int(np.argmax(Q[s]))
        ns, r, done = env.sample_step(s, a)
        s = ns
        path.append(list(env.rc(s)))
        if done:
            reached = s in env.goals
            break
    return {"path": path, "reached_goal": reached}


def _control_result(env, Q, rewards, steps_list, visits, final_eps, gamma=0.95, train_trace=None, window=25):
    values = np.max(Q, axis=1)
    policy = np.argmax(Q, axis=1)
    evaluation = evaluate_policy(env, Q)
    solve_trace, solve_reached = _solve_trace_from_policy(env, policy, Q=Q, gamma=gamma)
    path_info = greedy_path(env, Q)
    reached_goal = solve_reached if _is_puzzle(env) else path_info["reached_goal"]
    smoothed = moving_average(rewards, window)
    best_avg = max(moving_average(rewards, window))
    last = smoothed[-1] if smoothed else 0.0
    chart = _line_chart(
        "Learning curve (episode return)",
        "Episode",
        "Return",
        [
            {"name": "Return", "color": "#334155", "data": _round_list(downsample(rewards), 3)},
            {"name": f"Moving avg ({window})", "color": "#22d3ee", "data": _round_list(downsample(smoothed), 3)},
        ],
        x_max=max(1, len(rewards) - 1),
    )
    summary = _summary([
        ("Success rate", f"{evaluation['success_rate'] * 100:.1f}%"),
        ("Avg steps (greedy)", f"{evaluation['avg_steps']:.1f}"),
        ("Final avg return", f"{last:.2f}"),
        ("Best avg return", f"{best_avg:.2f}"),
        ("Final \u03b5", f"{final_eps:.3f}"),
    ])
    notes = [
        "Policy arrows come from argmax over Q-values for each state.",
        "Success rate is measured with a fully greedy policy after training.",
        "Greedy path from start: " + ("reached the goal." if reached_goal else "did not reach the goal."),
    ]
    kind = "puzzle" if _is_puzzle(env) else "grid"
    return {
        "kind": kind,
        "values": env.grid_values(values),
        "policy": env.grid_policy(policy),
        "visits": env.grid_counts(visits),
        "path": path_info["path"],
        "solve_trace": solve_trace,
        "train_trace": train_trace or [],
        "reached_goal": reached_goal,
        "evaluation": evaluation,
        "summary": summary,
        "chart": chart,
        "notes": notes,
    }


def _sample_episodes(episodes):
    if episodes <= 3:
        return set(range(episodes))
    return {0, episodes // 2, episodes - 1}


def q_learning(env, params):
    alpha = float(params.get("alpha", 0.1))
    gamma = float(params.get("gamma", 0.95))
    epsilon = float(params.get("epsilon", 0.2))
    decay = float(params.get("epsilon_decay", 0.995))
    min_eps = float(params.get("min_epsilon", 0.01))
    episodes = int(params.get("episodes", 1500))
    is_large_puzzle = _is_puzzle(env) and env.n_tiles >= 9
    max_steps = max(250, env.n_states) if is_large_puzzle else (max(40, env.rows * env.cols * 6) if _is_puzzle(env) else env.rows * env.cols * 4)
    eff_alpha = max(alpha, 0.4) if is_large_puzzle else alpha
    Q = np.zeros((env.n_states, 4))
    rewards = []
    steps_list = []
    visits = np.zeros(env.n_states)
    eps = epsilon
    tracked_eps = _sample_episodes(episodes)
    train_trace = []
    for ep in range(episodes):
        exploring = is_large_puzzle and ep < (episodes * 2) // 3
        s = random.choice(env.valid_states) if exploring else env.start
        ep_eps = max(eps, 0.25) if exploring else eps
        total = 0.0
        steps = 0
        record_ep = ep in tracked_eps
        while True:
            a, mode = _choose_action(Q, s, ep_eps)
            ns, r, done = env.sample_step(s, a)
            q_before = float(Q[s, a])
            next_best = 0.0 if done else float(np.max(Q[ns]))
            target = float(r) if done else float(r) + gamma * next_best
            td_err = target - q_before
            Q[s, a] = q_before + eff_alpha * td_err
            q_after = float(Q[s, a])
            visits[s] += 1
            total += r
            steps += 1
            if record_ep and steps <= 12:
                arrow = ACTION_ARROWS[a]
                train_trace.append({
                    "phase": "train",
                    "episode": ep + 1,
                    "step": steps,
                    "state": _state_repr(env, s),
                    "next_state": _state_repr(env, ns),
                    "action": ACTION_NAMES[a],
                    "arrow": arrow,
                    "reward": round(float(r), 3),
                    "done": bool(done),
                    "epsilon": round(float(eps), 3),
                    "mode": mode,
                    "q_values": [round(float(x), 3) for x in Q[s]],
                    "q_before": round(q_before, 3),
                    "q_after": round(q_after, 3),
                    "td_target": round(target, 3),
                    "td_error": round(td_err, 3),
                    "formula_eval": f"Q(S,{arrow}) \u2190 {q_before:.3f} + {alpha:g}\u00d7[{r:+.1f} + {gamma:g}\u00d7{next_best:.3f} \u2212 {q_before:.3f}] = {q_after:.3f}",
                })
            s = ns
            if done or steps >= max_steps:
                break
        rewards.append(total)
        steps_list.append(steps)
        eps = max(min_eps, eps * decay)
    return _control_result(env, Q, rewards, steps_list, visits, eps, gamma=gamma, train_trace=train_trace)


def sarsa(env, params):
    alpha = float(params.get("alpha", 0.1))
    gamma = float(params.get("gamma", 0.95))
    epsilon = float(params.get("epsilon", 0.2))
    decay = float(params.get("epsilon_decay", 0.995))
    min_eps = float(params.get("min_epsilon", 0.01))
    episodes = int(params.get("episodes", 1500))
    is_large_puzzle = _is_puzzle(env) and env.n_tiles >= 9
    max_steps = max(250, env.n_states) if is_large_puzzle else (max(40, env.rows * env.cols * 6) if _is_puzzle(env) else env.rows * env.cols * 4)
    eff_alpha = max(alpha, 0.4) if is_large_puzzle else alpha
    Q = np.zeros((env.n_states, 4))
    rewards = []
    steps_list = []
    visits = np.zeros(env.n_states)
    eps = epsilon
    tracked_eps = _sample_episodes(episodes)
    train_trace = []
    for ep in range(episodes):
        exploring = is_large_puzzle and ep < (episodes * 2) // 3
        s = random.choice(env.valid_states) if exploring else env.start
        ep_eps = max(eps, 0.25) if exploring else eps
        a, mode = _choose_action(Q, s, ep_eps)
        total = 0.0
        steps = 0
        record_ep = ep in tracked_eps
        while True:
            ns, r, done = env.sample_step(s, a)
            q_before = float(Q[s, a])
            if done:
                next_val = 0.0
                target = float(r)
                next_a = None
                next_mode = "greedy"
            else:
                next_a, next_mode = _choose_action(Q, ns, ep_eps)
                next_val = float(Q[ns, next_a])
                target = float(r) + gamma * next_val
            td_err = target - q_before
            Q[s, a] = q_before + eff_alpha * td_err
            q_after = float(Q[s, a])
            visits[s] += 1
            total += r
            steps += 1
            if record_ep and steps <= 12:
                arrow = ACTION_ARROWS[a]
                train_trace.append({
                    "phase": "train",
                    "episode": ep + 1,
                    "step": steps,
                    "state": _state_repr(env, s),
                    "next_state": _state_repr(env, ns),
                    "action": ACTION_NAMES[a],
                    "arrow": arrow,
                    "reward": round(float(r), 3),
                    "done": bool(done),
                    "epsilon": round(float(eps), 3),
                    "mode": mode,
                    "q_values": [round(float(x), 3) for x in Q[s]],
                    "q_before": round(q_before, 3),
                    "q_after": round(q_after, 3),
                    "td_target": round(target, 3),
                    "td_error": round(td_err, 3),
                    "formula_eval": f"Q(S,{arrow}) \u2190 {q_before:.3f} + {alpha:g}\u00d7[{r:+.1f} + {gamma:g}\u00d7{next_val:.3f} \u2212 {q_before:.3f}] = {q_after:.3f}",
                })
            s = ns
            if done or steps >= max_steps:
                break
            a = next_a
            mode = next_mode
        rewards.append(total)
        steps_list.append(steps)
        eps = max(min_eps, eps * decay)
    return _control_result(env, Q, rewards, steps_list, visits, eps, gamma=gamma, train_trace=train_trace)
