"""Learned containment policies (Track B).

A LinearPolicy maps the 5-dim observation through a linear score + sigmoid to a
detection level, and is trained with the Cross-Entropy Method (CEM) — a robust,
dependency-light optimizer (no torch needed) well suited to a short, cheap
parameter vector and a noisy episodic objective.
"""
from __future__ import annotations
import numpy as np
from .env import ContainmentEnv
from .baselines import Policy


def _sigmoid(x): return 1.0 / (1.0 + np.exp(-x))


class LinearPolicy(Policy):
    name = "learned-cem"
    def __init__(self, n_actions: int, theta: np.ndarray):
        super().__init__(n_actions)
        self.theta = np.asarray(theta, float)   # [w0..w4, b]
    def __call__(self, obs):
        s = _sigmoid(self.theta[:5] @ np.asarray(obs) + self.theta[5])
        return int(np.clip(round(s * (self.A - 1)), 0, self.A - 1))


def rollout_objective(theta, task, graphs, n_actions, seeds) -> float:
    """Mean cost-normalized objective for a LinearPolicy(theta) over graph x seed."""
    pol = LinearPolicy(n_actions, theta)
    vals = []
    for (nb, origin, meta) in graphs:
        for s in seeds:
            env = ContainmentEnv(nb, origin=origin, lr=task.lr, lb_max=task.lb_max,
                                 n_actions=task.n_actions, chunk=task.chunk, lam=task.lam,
                                 horizon=task.horizon, init_red=task.init_red, seed=s)
            obs, _ = env.reset(seed=s)
            while True:
                obs, _, term, trunc, info = env.step(pol(obs))
                if term or trunc:
                    break
            vals.append(info["overspent_frac"] + task.lam * info["intensity"])
    return float(np.mean(vals))


def cem_train(task, graphs, n_actions, iters=6, pop=16, elite=4,
              eval_eps=3, seed=0, log=print):
    """Cross-Entropy Method over the 6-D policy parameters. Returns (best_theta,
    curve) where curve[i] is the best mean-objective after iteration i."""
    rng = np.random.default_rng(seed)
    mu = np.zeros(6); sigma = np.ones(6) * 1.5
    curve = []
    best_theta, best_val = None, np.inf
    for it in range(iters):
        cand = rng.normal(mu, sigma, size=(pop, 6))
        eval_seeds = [1000 * k + 3 for k in range(eval_eps)]
        vals = np.array([rollout_objective(c, task, graphs, n_actions, eval_seeds) for c in cand])
        idx = np.argsort(vals)[:elite]
        mu = cand[idx].mean(0); sigma = cand[idx].std(0) + 1e-3
        if vals[idx[0]] < best_val:
            best_val = float(vals[idx[0]]); best_theta = cand[idx[0]].copy()
        curve.append(best_val)
        log(f"    iter {it}: best={best_val:.3f}  elite_mean={vals[idx].mean():.3f}")
    return best_theta, curve
