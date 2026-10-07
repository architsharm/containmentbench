"""Learned targeter (unifies Track B's learning with Track C's targeting).

Tracks A/B: scalar global mitigation rate hits a ceiling on hub/mobility graphs.
Track C: fact-checking the highest-DEGREE believer beats random on scale-free graphs.
Question here: can a *learned* priority — scoring each believer by several cheap,
local features (degree, active frontier, infected-neighbour load) — beat the pure
degree heuristic? We learn the feature weights with CEM and compare.

score(node) = w . [degree, white-neighbours, red-neighbours, 1]  (all /max-degree)
The DEGREE heuristic is the special case w=[1,0,0,0]; FRONTIER is w=[0,1,0,0].
"""
from __future__ import annotations
import numpy as np
from .misinfo import barabasi_albert, random_geometric


def _make(kind, n, rng):
    return barabasi_albert(n, 2, rng) if kind == "scale-free" else random_geometric(n, 6.0, rng)


def targeted_factcheck(neighbors, degrees, lr, budget, w, rng, origin, maxdeg,
                       init_red=20) -> float:
    """Rumour spread + budgeted fact-checking; when a fact-check fires, convert the
    believer with the highest learned score (or a random believer if w is None).
    Seeds an established outbreak of `init_red` believers (BFS blob from origin) so
    the targeting policy meaningfully affects the outcome."""
    n = len(neighbors)
    state = np.zeros(n, dtype=np.int8)
    red_pos = np.full(n, -1, dtype=np.int64)
    reds: list[int] = []
    frontier = [int(origin)]; state[origin] = 1
    while frontier and len(reds) < init_red:
        s = frontier.pop(0); red_pos[s] = len(reds); reds.append(s)
        for y in neighbors[s]:
            y = int(y)
            if state[y] == 0 and len(reds) + len(frontier) < init_red:
                state[y] = 1; frontier.append(y)
    for s in frontier:
        red_pos[s] = len(reds); reds.append(s)
    reach = len(reds)
    md = float(maxdeg)
    it = 0; cap = 60 * n
    while reds and it < cap:
        it += 1
        spread = lr * len(reds)
        total = spread + budget
        if rng.random() * total < spread:                    # rumour spreads
            site = reds[rng.integers(len(reds))]
            nb = neighbors[site]
            if len(nb) == 0:
                continue
            x = int(nb[rng.integers(len(nb))])
            if state[x] == 0:
                state[x] = 1; red_pos[x] = len(reds); reds.append(x); reach += 1
        else:                                                 # fact-check fires
            if w is None:
                x = reds[rng.integers(len(reds))]
            else:
                best_x, best_s = reds[0], -1e18
                for r in reds:
                    nb = neighbors[r]
                    white = red = 0
                    for y in nb:
                        s = state[y]
                        if s == 0:
                            white += 1
                        elif s == 1:
                            red += 1
                    score = (w[0] * degrees[r] + w[1] * white + w[2] * red) / md + w[3]
                    if score > best_s:
                        best_s = score; best_x = r
                x = best_x
            p = int(red_pos[x]); last = reds[-1]
            reds[p] = last; red_pos[last] = p; reds.pop(); red_pos[x] = -1; state[x] = 2
    return reach / n


def mean_reach(kind, n, lr, budget, w, trials, seed, seed_mode="hub"):
    vals = []
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        nb, deg = _make(kind, n, rng)
        origin = int(np.argmax(deg)) if seed_mode == "hub" else int(rng.integers(n))
        vals.append(targeted_factcheck(nb, deg, lr, budget, w, rng, origin, deg.max()))
    return float(np.mean(vals))


def cem_train(kind, n, lr, budget, trials=6, iters=6, pop=12, elite=4, seed=0, log=print):
    rng = np.random.default_rng(seed)
    mu = np.array([1.0, 0.0, 0.0, 0.0]); sigma = np.ones(4) * 1.0
    best_w, best_v = None, np.inf
    for it in range(iters):
        cand = rng.normal(mu, sigma, size=(pop, 4))
        vals = np.array([mean_reach(kind, n, lr, budget, c, trials, seed=200) for c in cand])
        idx = np.argsort(vals)[:elite]
        mu = cand[idx].mean(0); sigma = cand[idx].std(0) + 1e-3
        if vals[idx[0]] < best_v:
            best_v = float(vals[idx[0]]); best_w = cand[idx[0]].copy()
        log(f"    iter {it}: best_reach={best_v:.4f}")
    return best_w, best_v
