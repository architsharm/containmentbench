"""Track C: misinformation containment as targeted chase-escape.

The chase-escape process *is* the rumour-vs-fact-check race: a rumour (Red) spreads
along social ties while fact-checks (Blue) convert believers back. Tracks A/B used
trail-confined mitigation with a global rate. Here we ask the question those tracks'
ceilings pointed to: on realistic (scale-free) social networks, does *targeting*
influential spreaders contain a rumour that trail-confined fact-checking cannot?

We add the Barabasi-Albert scale-free topology (hubs, like real social graphs) and a
fact-check budget that can be allocated by a targeting rule (random / highest-degree),
and measure the rumour's final reach vs budget.

Run: `python -m containment_bench.misinfo` from the repo root.
"""
from __future__ import annotations
import csv, os
import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "..", "results_misinfo")


def barabasi_albert(n: int, m: int, rng: np.random.Generator):
    """Scale-free graph via preferential attachment. Returns (neighbors, degrees)."""
    adj = [set() for _ in range(n)]
    repeated: list[int] = []
    for i in range(m):                      # seed clique
        for j in range(i + 1, m):
            adj[i].add(j); adj[j].add(i); repeated += [i, j]
    for new in range(m, n):
        chosen: set[int] = set()
        while len(chosen) < m:
            t = repeated[rng.integers(len(repeated))] if repeated else int(rng.integers(new))
            if t != new:
                chosen.add(t)
        for t in chosen:
            adj[new].add(t); adj[t].add(new); repeated += [new, t]
    neighbors = [np.array(sorted(a), dtype=np.int64) for a in adj]
    degrees = np.array([len(a) for a in adj], dtype=np.int64)
    return neighbors, degrees


def random_geometric(n: int, mean_degree: float, rng: np.random.Generator):
    r = float(np.sqrt(mean_degree / (np.pi * n)))
    pts = rng.random((n, 2)); r2 = r * r
    neighbors, degs = [], []
    for i in range(n):
        d2 = ((pts - pts[i]) ** 2).sum(1)
        idx = np.where((d2 > 0) & (d2 <= r2))[0].astype(np.int64)
        neighbors.append(idx); degs.append(len(idx))
    return neighbors, np.array(degs, dtype=np.int64)


def rumor_factcheck(neighbors, degrees, lr, budget, target, rng, origin=None) -> float:
    """Rumour spreads (Red -> White neighbour at rate lr per believer); fact-checks
    fire at total rate `budget`, each converting one Red to Blue chosen by `target`
    ('random' = trail-confined; 'degree' = highest-degree believer). Returns final
    rumour reach (fraction ever Red)."""
    n = len(neighbors)
    state = np.zeros(n, dtype=np.int8)
    red_pos = np.full(n, -1, dtype=np.int64)
    reds: list[int] = []
    if origin is None:
        origin = int(rng.integers(n))
    state[origin] = 1; red_pos[origin] = 0; reds.append(origin); reach = 1
    max_iters = 60 * n; it = 0
    while reds and it < max_iters:
        it += 1
        spread = lr * len(reds)
        total = spread + budget
        if rng.random() * total < spread:
            site = reds[rng.integers(len(reds))]
            nb = neighbors[site]
            if len(nb) == 0:
                continue
            x = int(nb[rng.integers(len(nb))])
            if state[x] == 0:
                state[x] = 1; red_pos[x] = len(reds); reds.append(x); reach += 1
        else:
            if target == "degree":
                x = max(reds, key=lambda r: degrees[r])   # fact-check the biggest hub believer
            else:                                          # 'random' / trail-confined
                x = reds[rng.integers(len(reds))]
            p = int(red_pos[x]); last = reds[-1]
            reds[p] = last; red_pos[last] = p; reds.pop(); red_pos[x] = -1; state[x] = 2
    return reach / n


def mean_reach(kind, n, lr, budget, target, trials, seed, seed_mode="random"):
    vals = []
    for t in range(trials):
        rng = np.random.default_rng(seed + t)
        if kind == "scale-free":
            nb, deg = barabasi_albert(n, 2, rng)
        else:
            nb, deg = random_geometric(n, 6.0, rng)
        origin = int(np.argmax(deg)) if seed_mode == "hub" else int(rng.integers(n))
        vals.append(rumor_factcheck(nb, deg, lr, budget, target, rng, origin=origin))
    return float(np.mean(vals))


def main():
    os.makedirs(OUT, exist_ok=True)
    n, lr, trials = 1200, 1.0, 60
    rows = []
    print(f"Rumour reach vs fact-check budget (n={n}, lr={lr}, {trials} trials)")

    # (A) Topology-dependent critical budget: scale-free vs RGG, random fact-checking.
    budgets = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    print("\n== (A) critical budget by topology (random fact-checking) ==  budget: "
          + "  ".join(f"{b:>4}" for b in budgets))
    for kind in ["scale-free", "rgg"]:
        reaches = [mean_reach(kind, n, lr, b, "random", trials, 100) for b in budgets]
        for b, rr in zip(budgets, reaches):
            rows.append(dict(scenario="topology", topology=kind, target="random", budget=b, reach=rr))
        print(f"  {kind:<10} " + "  ".join(f"{r:>5.3f}" for r in reaches))

    # (B) Targeting on hub-seeded scale-free (the adversarial misinformation case).
    print("\n== (B) hub-seeded scale-free: random vs degree-targeted ==  budget: "
          + "  ".join(f"{b:>4}" for b in budgets))
    for target in ["random", "degree"]:
        reaches = [mean_reach("scale-free", n, lr, b, target, trials, 100, seed_mode="hub") for b in budgets]
        for b, rr in zip(budgets, reaches):
            rows.append(dict(scenario="targeting", topology="scale-free-hub", target=target, budget=b, reach=rr))
        print(f"  {target:<10} " + "  ".join(f"{r:>5.3f}" for r in reaches))

    with open(os.path.join(OUT, "misinfo.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["scenario", "topology", "target", "budget", "reach"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {OUT}/misinfo.csv")


if __name__ == "__main__":
    main()
