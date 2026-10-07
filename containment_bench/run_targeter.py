"""Train the learned targeter and compare to heuristic targeting rules.

Run: `python -m containment_bench.run_targeter` from the repo root.
Writes results_targeter/targeter.csv.
"""
from __future__ import annotations
import csv, os
import numpy as np
from .targeter import cem_train, mean_reach

OUT = os.path.join(os.path.dirname(__file__), "..", "results_targeter")
DEGREE = np.array([1.0, 0.0, 0.0, 0.0])
FRONTIER = np.array([0.0, 1.0, 0.0, 0.0])


def main():
    os.makedirs(OUT, exist_ok=True)
    n, lr, train_budget = 1000, 1.0, 8.0
    print(f"Training learned targeter (scale-free, hub-seeded, budget={train_budget})")
    w, _ = cem_train("scale-free", n, lr, train_budget, trials=6, iters=6, pop=12, elite=4, seed=1)
    w = w / (np.abs(w).max() + 1e-9)                     # normalize for readability
    print(f"  learned weights [deg, frontier, red, bias] = {np.round(w, 2)}")

    policies = {"random": None, "degree": DEGREE, "frontier": FRONTIER, "learned": w}
    rows = []
    heldout = 900                                        # disjoint from training seed (200)

    print("\n== scale-free (hub-seeded): rumour reach vs budget ==")
    budgets = [6.0, 8.0, 12.0, 16.0]
    print("  policy     " + "  ".join(f"b={b:g}" for b in budgets))
    for name, pol in policies.items():
        reaches = [mean_reach("scale-free", n, lr, b, pol, 40, seed=heldout) for b in budgets]
        for b, rr in zip(budgets, reaches):
            rows.append(dict(topology="scale-free", policy=name, budget=b, reach=rr))
        print(f"  {name:<9} " + "  ".join(f"{r:>5.3f}" for r in reaches))

    print("\n== RGG (no hubs) control, budget=8 ==")
    for name, pol in policies.items():
        rr = mean_reach("rgg", n, lr, 8.0, pol, 40, seed=heldout)
        rows.append(dict(topology="rgg", policy=name, budget=8.0, reach=rr))
        print(f"  {name:<9} {rr:.3f}")

    with open(os.path.join(OUT, "targeter.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["topology", "policy", "budget", "reach"])
        wr.writeheader(); wr.writerows(rows)
    with open(os.path.join(OUT, "weights.txt"), "w") as f:
        f.write("learned weights [degree, frontier, red, bias]: " + " ".join(f"{x:.3f}" for x in w) + "\n")
    print(f"\nWrote {OUT}/targeter.csv")


if __name__ == "__main__":
    main()
