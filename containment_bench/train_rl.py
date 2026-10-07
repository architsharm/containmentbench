"""Track B: train a learned containment policy (CEM) and compare to baselines.

Run: `python -m containment_bench.train_rl` from the repo root.
Writes results_rl/learned_vs_baseline.csv and curves.csv.
"""
from __future__ import annotations
import csv, os, time
import numpy as np
from .tasks import Task
from . import baselines as B
from .agents import LinearPolicy, cem_train, rollout_objective

OUT = os.path.join(os.path.dirname(__file__), "..", "results_rl")


def rl_tasks():
    # smaller than the main suite so pure-Python CEM training is quick; one graph
    # realization each (a limitation noted in the paper).
    return [
        Task("lattice-48", "lattice", 48, lr=0.6, lb_max=2.0, init_red=9, horizon=250, lam=0.3, n_graphs=1),
        Task("rgg-1000",   "rgg",   1000, lr=0.6, lb_max=2.0, init_red=9, horizon=250, lam=0.3, n_graphs=1),
        Task("rwp-1000",   "rwp",   1000, lr=0.6, lb_max=2.0, init_red=9, horizon=250, lam=0.3, n_graphs=1),
    ]


def eval_policy(pol, task, graphs, seeds):
    of, it = [], []
    for (nb, origin, meta) in graphs:
        from .env import ContainmentEnv
        for s in seeds:
            env = ContainmentEnv(nb, origin=origin, lr=task.lr, lb_max=task.lb_max,
                                 n_actions=task.n_actions, chunk=task.chunk, lam=task.lam,
                                 horizon=task.horizon, init_red=task.init_red, seed=s)
            obs, _ = env.reset(seed=s)
            while True:
                obs, _, term, trunc, info = env.step(pol(obs))
                if term or trunc:
                    break
            of.append(info["overspent_frac"]); it.append(info["intensity"])
    of = np.array(of); it = np.array(it)
    return of.mean(), it.mean(), (of + task.lam * it).mean()


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, curves = [], []
    heldout = [7000 + s for s in range(15)]            # eval seeds, disjoint from training
    for task in rl_tasks():
        graphs = [task.build(0)]
        print(f"\n### train on {task.name} ({task.topo})")
        t0 = time.time()
        theta, curve = cem_train(task, graphs, task.n_actions,
                                 iters=6, pop=14, elite=4, eval_eps=3, seed=1)
        for i, v in enumerate(curve):
            curves.append(dict(task=task.name, iter=i, best_objective=v))
        learned = LinearPolicy(task.n_actions, theta)
        # compare learned vs the strongest baselines on held-out seeds
        cand = {
            "learned-cem": learned,
            "reactive-front": B.Reactive(task.n_actions, gain=2.0),
            "max-detect": B.MaxDetect(task.n_actions),
            "fixed-rate": B.FixedRate(task.n_actions, 2.0 * task.lr, task.lb_max),
            "no-detect": B.NoDetect(task.n_actions),
        }
        print(f"  trained in {time.time()-t0:.1f}s; theta={np.round(theta,2)}")
        for name, pol in cand.items():
            of, it, obj = eval_policy(pol, task, graphs, heldout)
            rows.append(dict(task=task.name, policy=name, overspent=of, cost=it, objective=obj))
            print(f"    {name:<16} overspent={of:.3f} cost={it:.3f} objective={obj:.3f}")

    with open(os.path.join(OUT, "learned_vs_baseline.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "policy", "overspent", "cost", "objective"])
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(OUT, "curves.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "iter", "best_objective"])
        w.writeheader(); w.writerows(curves)
    print(f"\nWrote {OUT}/learned_vs_baseline.csv and curves.csv")


if __name__ == "__main__":
    main()
