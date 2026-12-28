import heapq
import random

import numpy as np

ACTION_DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
ACTION_NAMES = ["up", "right", "down", "left"]
ACTION_ARROWS = ["\u2191", "\u2192", "\u2193", "\u2190"]


class GridEnv:
    def __init__(self, grid, slip=0.0, step_reward=-1.0, goal_reward=10.0, hole_reward=-10.0):
        self.grid = [list(row) for row in grid]
        self.rows = len(self.grid)
        self.cols = len(self.grid[0])
        self.slip = float(slip)
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.hole_reward = float(hole_reward)
        self.n_states = self.rows * self.cols
        self.walls = set()
        self.holes = set()
        self.goals = set()
        self.start = None
        for r in range(self.rows):
            for c in range(self.cols):
                ch = self.grid[r][c]
                s = self.index(r, c)
                if ch == "#":
                    self.walls.add(s)
                elif ch == "H":
                    self.holes.add(s)
                elif ch == "G":
                    self.goals.add(s)
                elif ch == "S":
                    self.start = s
        if self.start is None:
            self.start = next(s for s in range(self.n_states) if s not in self.walls)
        self.terminal = self.holes | self.goals
        self.valid_states = [s for s in range(self.n_states) if s not in self.walls]
        self.model = self._build_model()

    def index(self, r, c):
        return r * self.cols + c

    def rc(self, s):
        return s // self.cols, s % self.cols

    def is_wall(self, s):
        return s in self.walls

    def is_terminal(self, s):
        return s in self.terminal

    def _move(self, s, action):
        r, c = self.rc(s)
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            nr, nc = r, c
        ns = self.index(nr, nc)
        if ns in self.walls:
            ns = s
        if ns in self.holes:
            return ns, self.hole_reward, True
        if ns in self.goals:
            return ns, self.goal_reward, True
        return ns, self.step_reward, False

    def _build_model(self):
        model = [None] * self.n_states
        for s in self.valid_states:
            if s in self.terminal:
                model[s] = [[(1.0, s, 0.0, True)] for _ in range(4)]
                continue
            actions = []
            for a in range(4):
                dist = {}
                if self.slip > 0.0:
                    outcomes = [
                        (1.0 - self.slip, a),
                        (self.slip / 2.0, (a - 1) % 4),
                        (self.slip / 2.0, (a + 1) % 4),
                    ]
                else:
                    outcomes = [(1.0, a)]
                for prob, aa in outcomes:
                    if prob <= 0.0:
                        continue
                    ns, r, d = self._move(s, aa)
                    key = (ns, r, d)
                    dist[key] = dist.get(key, 0.0) + prob
                actions.append([(p, ns, r, d) for (ns, r, d), p in dist.items()])
            model[s] = actions
        return model

    def sample_step(self, s, a):
        trans = self.model[s][a]
        x = random.random()
        acc = 0.0
        for p, ns, r, d in trans:
            acc += p
            if x <= acc:
                return ns, r, d
        ns, r, d = trans[-1]
        return ns, r, d

    def grid_values(self, values):
        out = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                s = self.index(r, c)
                row.append(None if s in self.walls else round(float(values[s]), 4))
            out.append(row)
        return out

    def grid_policy(self, policy):
        out = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                s = self.index(r, c)
                if s in self.walls or s in self.terminal:
                    row.append(None)
                else:
                    row.append(ACTION_ARROWS[int(policy[s])])
            out.append(row)
        return out

    def grid_counts(self, counts):
        out = []
        for r in range(self.rows):
            row = []
            for c in range(self.cols):
                s = self.index(r, c)
                row.append(None if s in self.walls else int(counts[s]))
            out.append(row)
        return out

    def meta(self):
        return {
            "kind": "grid",
            "rows": self.rows,
            "cols": self.cols,
            "cells": [list(row) for row in self.grid],
            "start": list(self.rc(self.start)),
            "walls": [list(self.rc(s)) for s in sorted(self.walls)],
            "goals": [list(self.rc(s)) for s in sorted(self.goals)],
            "holes": [list(self.rc(s)) for s in sorted(self.holes)],
            "actions": ACTION_NAMES,
        }


class RandomWalk:
    def __init__(self):
        self.n_nonterminal = 5
        self.n_states = 7
        self.start = 3
        self.terminal = {0, 6}
        self.labels = ["L", "A", "B", "C", "D", "E", "R"]

    def step(self, s):
        if random.random() < 0.5:
            ns = s - 1
        else:
            ns = s + 1
        done = ns in self.terminal
        reward = 1.0 if ns == self.n_states - 1 else 0.0
        return ns, reward, done

    def mrp(self):
        n = self.n_nonterminal
        P = np.zeros((n, n))
        R = np.zeros(n)
        for i in range(n):
            s = i + 1
            if s - 1 >= 1:
                P[i, i - 1] += 0.5
            if s + 1 <= n:
                P[i, i + 1] += 0.5
            if s + 1 == self.n_states - 1:
                R[i] += 0.5 * 1.0
        return P, R

    def true_values(self, gamma):
        P, R = self.mrp()
        A = np.eye(self.n_nonterminal) - gamma * P
        return np.linalg.solve(A, R)

    def meta(self):
        return {
            "kind": "chain",
            "n_states": self.n_states,
            "start": self.start,
            "labels": self.labels,
            "terminals": {"left": 0, "right": self.n_states - 1},
        }


class ImagePuzzleEnv:
    """Sliding tile puzzle environment supporting 2x2, 2x3, 3x3, 4x4, and 5x5 grids."""

    def __init__(self, rows=2, cols=3, start_board=None, scramble_steps=6, step_reward=-1.0, goal_reward=10.0):
        self.rows = int(rows)
        self.cols = int(cols)
        self.n_tiles = self.rows * self.cols
        if self.n_tiles not in (4, 6, 9, 16, 25):
            raise ValueError("ImagePuzzleEnv supports 2x2, 2x3, 3x3, 4x4, or 5x5 grids.")
        self.blank = self.n_tiles - 1
        self.step_reward = float(step_reward)
        self.goal_reward = float(goal_reward)
        self.goal_board = tuple(range(self.n_tiles))

        if start_board is not None and len(start_board) == self.n_tiles:
            candidate = tuple(int(x) for x in start_board)
            self.start_board = candidate if candidate != self.goal_board else self._scramble(scramble_steps)
        else:
            self.start_board = self._scramble(scramble_steps)

        if self.n_tiles <= 6:
            self.states, self.state_to_idx = self._enumerate_reachable()
        else:
            self.states, self.state_to_idx = self._build_bounded_graph(self.start_board, max_states=220)

        self.n_states = len(self.states)
        self.goal_idx = self.state_to_idx[self.goal_board]
        self.goals = {self.goal_idx}
        self.holes = set()
        self.walls = set()
        self.terminal = {self.goal_idx}
        self.valid_states = list(range(self.n_states))
        self.start = self.state_to_idx[self.start_board]
        self.model = self._build_model()

    def _manhattan(self, board):
        dist = 0
        for idx, tile in enumerate(board):
            if tile == self.blank:
                continue
            r, c = idx // self.cols, idx % self.cols
            tr, tc = tile // self.cols, tile % self.cols
            dist += abs(r - tr) + abs(c - tc)
        return dist

    def _build_bounded_graph(self, start_board, max_states=1500):
        # Guided A* (f = g + 4.5 * manhattan) finds a short valid path from full scramble
        pq = [(4.5 * self._manhattan(start_board), 0, start_board)]
        came_from = {start_board: None}
        g_score = {start_board: 0}
        counter = 1
        found = start_board == self.goal_board

        while pq and counter < 60000:
            _, g, curr = heapq.heappop(pq)
            if curr == self.goal_board:
                found = True
                break
            if g > g_score.get(curr, 10**9):
                continue
            for a in range(4):
                nxt = self._swap(curr, a)
                ng = g + 1
                if ng < g_score.get(nxt, 10**9):
                    g_score[nxt] = ng
                    came_from[nxt] = curr
                    f = ng + 4.5 * self._manhattan(nxt)
                    heapq.heappush(pq, (f, ng, nxt))
                    counter += 1

        visited = {self.goal_board: 0}
        queue = [self.goal_board]

        if found:
            path = []
            curr = self.goal_board
            while curr is not None:
                path.append(curr)
                curr = came_from.get(curr)
            for node in reversed(path):
                if node not in visited:
                    visited[node] = len(queue)
                    queue.append(node)
        elif start_board not in visited:
            visited[start_board] = len(queue)
            queue.append(start_board)

        # Expand local neighborhood around path & goal for RL exploration
        head = 0
        while head < len(queue) and len(queue) < max_states:
            curr = queue[head]
            head += 1
            for a in range(4):
                nxt = self._swap(curr, a)
                if nxt not in visited:
                    visited[nxt] = len(queue)
                    queue.append(nxt)
                    if len(queue) >= max_states:
                        break
        return queue, visited

    def _swap(self, board, action):
        idx = board.index(self.blank)
        r, c = idx // self.cols, idx % self.cols
        dr, dc = ACTION_DELTAS[action]
        nr, nc = r + dr, c + dc
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            return board
        nidx = nr * self.cols + nc
        lst = list(board)
        lst[idx], lst[nidx] = lst[nidx], lst[idx]
        return tuple(lst)

    def _enumerate_reachable(self):
        visited = {self.goal_board: 0}
        queue = [self.goal_board]
        head = 0
        while head < len(queue):
            curr = queue[head]
            head += 1
            for a in range(4):
                nxt = self._swap(curr, a)
                if nxt not in visited:
                    visited[nxt] = len(queue)
                    queue.append(nxt)
        return queue, visited

    def _scramble(self, steps):
        curr = self.goal_board
        last_action = None
        for _ in range(max(1, int(steps))):
            valid_actions = []
            for a in range(4):
                if last_action is not None and (a + 2) % 4 == last_action:
                    continue
                if self._swap(curr, a) != curr:
                    valid_actions.append(a)
            if not valid_actions:
                valid_actions = [a for a in range(4) if self._swap(curr, a) != curr]
            a = random.choice(valid_actions)
            curr = self._swap(curr, a)
            last_action = a
        if curr == self.goal_board:
            for a in range(4):
                nxt = self._swap(curr, a)
                if nxt != curr:
                    return nxt
        return curr

    def _build_model(self):
        model = [None] * self.n_states
        use_shaping = self.n_tiles >= 9
        for s, board in enumerate(self.states):
            if s in self.terminal:
                model[s] = [[(1.0, s, 0.0, True)] for _ in range(4)]
                continue
            d_curr = self._manhattan(board) if use_shaping else 0
            actions = []
            for a in range(4):
                nxt_board = self._swap(board, a)
                ns = self.state_to_idx.get(nxt_board)
                if ns is None:
                    actions.append([(1.0, s, self.step_reward - 0.5, False)])
                elif ns == self.goal_idx:
                    actions.append([(1.0, ns, self.goal_reward, True)])
                else:
                    shaping = 0.3 * (d_curr - self._manhattan(nxt_board)) if use_shaping else 0.0
                    actions.append([(1.0, ns, self.step_reward + shaping, False)])
            model[s] = actions
        return model

    def sample_step(self, s, a):
        _, ns, r, d = self.model[s][a][0]
        return ns, r, d

    def board_for_state(self, s):
        return list(self.states[s])

    def grid_values(self, values):
        return []

    def grid_policy(self, policy):
        return []

    def grid_counts(self, counts):
        return []

    def meta(self):
        return {
            "kind": "puzzle",
            "rows": self.rows,
            "cols": self.cols,
            "n_tiles": self.n_tiles,
            "blank": self.blank,
            "start_board": list(self.start_board),
            "goal_board": list(self.goal_board),
            "n_states": self.n_states,
            "actions": ACTION_NAMES,
        }
