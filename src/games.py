"""Four tiny grid games with a shared interface (3 channels x 8 x 8 observation, 5 actions) and scripted experts.

Channels: 0 = agent, 1 = objects (good things), 2 = hazards (bad things).
Actions:  0 = noop, 1 = left, 2 = right, 3 = up, 4 = down.
"""
import numpy as np

N = 8
ACTIONS = ["noop", "left", "right", "up", "down"]
DESCRIPTIONS = {
    "catch": "Catch: the agent sits on the bottom row and moves left/right; one object falls from the top one row per step; the agent scores by being under the object when it reaches the bottom row.",
    "dodge": "Dodge: the agent sits on the bottom row and moves left/right; hazards fall from the top one row per step; the agent must not be under a hazard when it reaches the bottom row.",
    "cross": "Crossing: the agent starts on the bottom row and moves up/down; hazards (cars) slide horizontally along the middle rows and wrap around; the agent scores by reaching the top row without being hit.",
    "forage": "Forage: the agent moves in four directions anywhere on the grid; one object (food) sits still somewhere and one hazard (a ghost) chases the agent; the agent scores by reaching the food without being caught.",
}
GAMES = list(DESCRIPTIONS)
MOVES = {0: (0, 0), 1: (0, -1), 2: (0, 1), 3: (-1, 0), 4: (1, 0)}


def clip(v):
    return int(min(max(v, 0), N - 1))


class Game:
    def __init__(self, name, rng):
        self.name, self.rng = name, rng
        self.reset()

    def reset(self):
        r = self.rng
        self.t, self.done, self.score = 0, False, 0
        if self.name in ("catch", "dodge"):
            self.agent = [N - 1, int(r.integers(N))]
            self.items = [[0, int(r.integers(N))]] if self.name == "catch" else [[int(r.integers(0, 3)), int(r.integers(N))] for _ in range(2)]
        elif self.name == "cross":
            self.agent = [N - 1, int(r.integers(N))]
            self.cars = [[row, int(r.integers(N)), int(r.choice([-1, 1]))] for row in range(1, N - 1)]
        else:
            self.agent = [int(r.integers(N)), int(r.integers(N))]
            self.food = [int(r.integers(N)), int(r.integers(N))]
            while self.food == self.agent:
                self.food = [int(r.integers(N)), int(r.integers(N))]
            self.ghost = self._far_cell()
        return self.obs()

    def _far_cell(self):
        while True:
            c = [int(self.rng.integers(N)), int(self.rng.integers(N))]
            if abs(c[0] - self.agent[0]) + abs(c[1] - self.agent[1]) >= 6:
                return c

    def obs(self):
        o = np.zeros((3, N, N), np.float32)
        o[0, self.agent[0], self.agent[1]] = 1
        if self.name == "catch":
            for it in self.items:
                o[1, it[0], it[1]] = 1
        elif self.name == "dodge":
            for it in self.items:
                o[2, it[0], it[1]] = 1
        elif self.name == "cross":
            for c in self.cars:
                o[2, c[0], c[1]] = 1
        else:
            o[1, self.food[0], self.food[1]] = 1
            o[2, self.ghost[0], self.ghost[1]] = 1
        return o.ravel()

    def step(self, a):
        dr, dc = MOVES[int(a)]
        self.t += 1
        if self.name in ("catch", "dodge"):
            self.agent[1] = clip(self.agent[1] + dc)
            for it in self.items:
                it[0] += 1
            landed = [it for it in self.items if it[0] == N - 1]
            for it in landed:
                hit = it[1] == self.agent[1]
                self.score += int(hit) if self.name == "catch" else -int(hit)
            self.items = [it for it in self.items if it[0] < N - 1]
            while len(self.items) < (1 if self.name == "catch" else 2):
                self.items.append([0, int(self.rng.integers(N))])
            self.done = self.t >= 40
        elif self.name == "cross":
            self.agent[0] = clip(self.agent[0] + dr)
            for c in self.cars:
                c[1] = (c[1] + c[2]) % N
            if any(c[0] == self.agent[0] and c[1] == self.agent[1] for c in self.cars):
                self.score -= 1
                self.agent = [N - 1, self.agent[1]]
            if self.agent[0] == 0:
                self.score += 1
                self.agent = [N - 1, int(self.rng.integers(N))]
            self.done = self.t >= 60
        else:
            self.agent = [clip(self.agent[0] + dr), clip(self.agent[1] + dc)]
            if self.agent == self.food:
                self.score += 1
                self.food = [int(self.rng.integers(N)), int(self.rng.integers(N))]
            if self.t % 2 == 0:  # ghost moves every other step
                g = self.ghost
                if abs(g[0] - self.agent[0]) >= abs(g[1] - self.agent[1]):
                    g[0] += int(np.sign(self.agent[0] - g[0]))
                else:
                    g[1] += int(np.sign(self.agent[1] - g[1]))
            if self.ghost == self.agent:
                self.score -= 1
                self.ghost = self._far_cell()
            self.done = self.t >= 60
        return self.obs(), self.done


def expert(g):
    """Scripted expert action for the current state."""
    a_r, a_c = g.agent
    if g.name == "catch":
        it = g.items[0]
        return 0 if it[1] == a_c else (1 if it[1] < a_c else 2)
    if g.name == "dodge":
        danger = {it[1] for it in g.items if it[0] >= N - 4}
        if a_c not in danger:
            return 0
        for a, nc in ((1, a_c - 1), (2, a_c + 1)):
            if 0 <= nc < N and nc not in danger:
                return a
        return 1 if a_c > 0 else 2
    if g.name == "cross":
        def hit(row, col):
            return any(c[0] == row and (c[1] + c[2]) % N == col for c in g.cars)
        if not hit(a_r - 1, a_c):
            return 3
        if not hit(a_r, a_c):
            return 0
        return 4 if a_r < N - 1 else 0
    # forage
    fr, fc = g.food
    gr, gc = g.ghost
    best, best_v = 0, -1e9
    for a, (dr, dc) in MOVES.items():
        nr, nc = clip(a_r + dr), clip(a_c + dc)
        v = -(abs(fr - nr) + abs(fc - nc)) - 6.0 * (abs(gr - nr) + abs(gc - nc) <= 1)
        if v > best_v:
            best, best_v = a, v
    return best
