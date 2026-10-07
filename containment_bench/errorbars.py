"""Error bars for the rate-control comparison (Table 1).

Trains the CEM policy and evaluates every policy on the SAME held-out seed set as
`train_rl`, but records the per-seed objective so we can report mean +/- 1 s.d.
(n held-out seeds) for each policy and task. Same tasks/seeds as train_rl, so the
means reproduce learned_vs_baseline.csv; this adds the standard deviations.

Run: `python -m containment_bench.errorbars` from the repo root.
Writes results_rl/errorbars.csv.
"""
from __future__ import annotations
import csv, os
import numpy as np
from .env import ContainmentEnv
from . import baselines as B
from .agents import LinearPolicy, cem_train
from .train_rl import rl_tasks

OUT = os.path.join(os.path.dirname(__file__), "..", "results_rl")


def per_seed_objective(pol, task, graphs, seeds):
    """Return the array of per-seed objectives (over-spent + lam*intensity)."""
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
    return np.array(vals)


def main():
    os.makedirs(OUT, exist_ok=True)
    heldout = [7000 + s for s in range(15)]          # same eval seeds as train_rl
    rows = []
    for task in rl_tasks():
        graphs = [task.build(0)]
        theta, _ = cem_train(task, graphs, task.n_actions,
                             iters=6, pop=14, elite=4, eval_eps=3, seed=1)
        cand = {
            "learned-cem":    LinearPolicy(task.n_actions, theta),
            "reactive-front": B.Reactive(task.n_actions, gain=2.0),
            "max-detect":     B.MaxDetect(task.n_actions),
            "no-detect":      B.NoDetect(task.n_actions),
        }
        print(f"\n### {task.name} ({task.topo}), n={len(heldout)} held-out seeds")
        for name, pol in cand.items():
            v = per_seed_objective(pol, task, graphs, heldout)
            rows.append(dict(task=task.name, policy=name,
                             obj_mean=float(v.mean()), obj_std=float(v.std(ddof=1)),
                             n=len(v)))
            print(f"    {name:<15} objective = {v.mean():.3f} +/- {v.std(ddof=1):.3f}")
    with open(os.path.join(OUT, "errorbars.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "policy", "obj_mean", "obj_std", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {OUT}/errorbars.csv")


if __name__ == "__main__":
    main()
