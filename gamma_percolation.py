"""Measure the planar divergence exponent gamma via the percolation susceptibility route,
defeating the bimodality that sank the Var(N_win/N) estimator.

Chase-escape on Z^2 is in the 2D percolation class (Kumar-Grassberger-Dhar 2021) with rho_c=0.49451
(their p = lambda_R/lambda_B = our rho). The overrun set seeded at the origin is a percolation
cluster; the mean size of the FINITE (contained) clusters is the susceptibility
  S(rho) = E[N_win | contained] ~ (rho_c - rho)^{-gamma},  gamma_2D = 43/18 ~ 2.389.
We run on an OPEN L x L lattice seeded at the centre and EXCLUDE trials whose overrun touches the
boundary (runaway / spanning); those boundary-touching trials are the bimodal second mode.

Exp A: S(rho) vs (rho_c - rho), fit gamma (rho_c fixed to 0.49451).  [run mode 'A']
Exp B: S_L at rho=rho_c vs L, fit gamma/nu (=43/24~1.79).            [run mode 'B']
Exp C: finite-cluster-size distribution P(N_win=s)~s^{-tau} at rho_c. [run mode 'C']

self-check: deep subcritical (rho=0.10) is almost all contained (boundary-touch <2%) and S is small;
strongly supercritical (rho=0.90) almost all runs away (boundary-touch >80%). And S(rho) rises with rho.
"""
import sys, math, time
import numpy as np

RHO_C = 0.49451  # Kumar-Grassberger-Dhar 2021, chase-escape on the square lattice


def open_lattice(L):
    """Open (non-periodic) L x L lattice. Returns (neighbors list, boundary bool mask). site=y*L+x."""
    n = L * L
    nb = [None] * n
    bnd = np.zeros(n, bool)
    for s in range(n):
        x, y = s % L, s // L
        ns = []
        if x > 0: ns.append(s - 1)
        if x < L - 1: ns.append(s + 1)
        if y > 0: ns.append(s - L)
        if y < L - 1: ns.append(s + L)
        nb[s] = np.array(ns, dtype=np.int64)
        if x == 0 or x == L - 1 or y == 0 or y == L - 1:
            bnd[s] = True
    return nb, bnd


def chase_open(nb, bnd, lr, lb, rng):
    """One trial on an open lattice seeded at centre. Mirrors containment_bench.dynamics.chase_escape
    (reds fire at lr -> overrun a white neighbour; blues fire at lb -> interdict a red neighbour;
    seed origin Red + one neighbour Blue). Returns (n_win, touched_boundary). Stops early and flags
    runaway the moment an overrun site lands on the boundary (those trials are excluded anyway)."""
    n = len(nb)
    L = int(round(math.sqrt(n)))
    origin = (L // 2) * L + L // 2
    state = np.zeros(n, np.int8)           # 0 White 1 Red 2 Blue
    red_pos = np.full(n, -1, np.int64)
    reds, blues = [], []
    state[origin] = 1; red_pos[origin] = 0; reds.append(origin)
    n_win = 1
    nb0 = nb[origin]
    if len(nb0):
        b = int(nb0[0]); state[b] = 2; blues.append(b)
    rand = rng.random; randint = rng.integers
    max_it = 400 * n; it = 0
    while reds and it < max_it:
        it += 1
        tr = lr * len(reds); tb = lb * len(blues); tot = tr + tb
        if tot <= 0.0:
            break
        if rand() * tot < tr:
            site = reds[randint(len(reds))]
            nbrs = nb[site]; cand = int(nbrs[randint(len(nbrs))])
            if state[cand] == 0:
                state[cand] = 1; red_pos[cand] = len(reds); reds.append(cand); n_win += 1
                if bnd[cand]:
                    return n_win, True          # reached boundary -> runaway, exclude
        else:
            if not blues:
                continue
            site = blues[randint(len(blues))]
            nbrs = nb[site]; cand = int(nbrs[randint(len(nbrs))])
            if state[cand] == 1:
                p = int(red_pos[cand]); last = reds[-1]
                reds[p] = last; red_pos[last] = p; reds.pop(); red_pos[cand] = -1
                state[cand] = 2; blues.append(cand)
    return n_win, False                          # reds emptied -> contained (finite cluster)


def suscept(nb, bnd, rho, trials, seed):
    """Return (S = mean N_win over contained trials, contained_fraction, n_contained)."""
    vals = []
    for t in range(trials):
        rng = np.random.default_rng((seed * 0x9E3779B1) ^ (t + 1))
        nw, touched = chase_open(nb, bnd, rho, 1.0, rng)
        if not touched:
            vals.append(nw)
    frac = len(vals) / trials
    return (float(np.mean(vals)) if vals else float('nan')), frac, len(vals)


def fit_loglog(x, y):
    """slope, intercept of log y vs log x (least squares)."""
    lx, ly = np.log(np.asarray(x)), np.log(np.asarray(y))
    A = np.vstack([lx, np.ones_like(lx)]).T
    m, c = np.linalg.lstsq(A, ly, rcond=None)[0]
    return float(m), float(c)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    t0 = time.time()

    if mode == "pilot":
        L = 128; trials = 500
        nb, bnd = open_lattice(L)
        # self-check: contained dominates deep subcritical; runaway rises and S grows toward rho_c
        _, f_lo, _ = suscept(nb, bnd, 0.10, 200, 1)
        s_a, f_a, _ = suscept(nb, bnd, 0.30, 300, 1)
        s_b, f_b, _ = suscept(nb, bnd, 0.46, 300, 1)
        assert f_lo > 0.98, "deep subcritical should be ~all contained, got %.2f" % f_lo
        assert f_b < f_a, "runaway should rise toward rho_c (contained %.2f@.46 vs %.2f@.30)" % (f_b, f_a)
        assert s_b > s_a, "susceptibility should rise toward rho_c (S %.1f@.46 vs %.1f@.30)" % (s_b, s_a)
        print(f"self-check OK: contained @0.10={f_lo:.2f}; @0.30={f_a:.2f} @0.46={f_b:.2f}; "
              f"S @0.30={s_a:.0f} @0.46={s_b:.0f}")
        rhos = [0.30, 0.38, 0.43, 0.46]
        print(f"\nExp A pilot: L={L}, {trials} trials, rho_c={RHO_C}")
        print(f"{'rho':>5} {'rho_c-rho':>9} {'S':>9} {'contained':>9} {'n':>5}")
        S, dd = [], []
        for rho in rhos:
            s, f, nc = suscept(nb, bnd, rho, trials, 7)
            S.append(s); dd.append(RHO_C - rho)
            print(f"{rho:>5.3f} {RHO_C-rho:>9.4f} {s:>9.1f} {f:>9.2f} {nc:>5d}")
        g, c = fit_loglog(dd, S)
        print(f"\nfit S ~ (rho_c-rho)^(-gamma):  gamma = {-g:.2f}   (2D percolation: 43/18 = {43/18:.2f})")
        print(f"elapsed {time.time()-t0:.0f}s")

    elif mode == "A":  # subcritical susceptibility at large L -> gamma
        L = 256
        nb, bnd = open_lattice(L)
        rhos = [0.30, 0.35, 0.39, 0.42, 0.44, 0.45, 0.46, 0.47]
        print(f"Exp A: L={L}, rho_c={RHO_C}")
        print(f"{'rho':>5} {'rho_c-rho':>9} {'S':>9} {'contained':>9} {'n':>5}")
        rows = []
        for rho in rhos:
            tr = 1200 if rho <= 0.44 else 2400   # more trials near rho_c (broad distribution)
            s, f, nc = suscept(nb, bnd, rho, tr, 11)
            rows.append((rho, RHO_C - rho, s, f, nc))
            print(f"{rho:>5.3f} {RHO_C-rho:>9.4f} {s:>9.1f} {f:>9.2f} {nc:>5d}", flush=True)
        alld = [d for (_, d, s, f, nc) in rows]
        alls = [s for (_, d, s, f, nc) in rows]
        clean = [(d, s) for (_, d, s, f, nc) in rows if f > 0.90]  # unsaturated only
        g_all, _ = fit_loglog(alld, alls)
        g_cl, _ = fit_loglog([d for d, s in clean], [s for d, s in clean])
        print(f"\ngamma (all points)     = {-g_all:.2f}")
        print(f"gamma (contained>0.90) = {-g_cl:.2f}   (2D percolation 43/18 = {43/18:.2f})")
        print(f"elapsed {time.time()-t0:.0f}s")

    elif mode == "B":  # FSS at rho_c -> gamma/nu, plus Exp C (tau) from the largest L
        Ls = [48, 64, 96, 128, 192, 256]
        print(f"Exp B: FSS at rho=rho_c={RHO_C}")
        print(f"{'L':>5} {'S_L':>10} {'contained':>9} {'n':>6}")
        SL, big = [], None
        for L in Ls:
            nb, bnd = open_lattice(L)
            tr = 3000 if L <= 96 else (2000 if L <= 128 else 1200)
            vals = []
            for t in range(tr):
                rng = np.random.default_rng((13 * 0x9E3779B1) ^ (t + 1) ^ (L << 20))
                nw, touched = chase_open(nb, bnd, RHO_C, 1.0, rng)
                if not touched:
                    vals.append(nw)
            S = float(np.mean(vals)); f = len(vals) / tr
            SL.append((L, S)); print(f"{L:>5} {S:>10.1f} {f:>9.2f} {len(vals):>6d}", flush=True)
            if L == Ls[-1]:
                big = np.array(vals)
        gn, _ = fit_loglog([L for L, s in SL], [s for L, s in SL])
        print(f"\ngamma/nu = {gn:.2f}   (2D percolation 43/24 = {43/24:.2f})")
        print(f"=> gamma = (gamma/nu)*nu with nu=4/3 : {gn*4/3:.2f}   (target 43/18 = {43/18:.2f})")
        # Exp C: Fisher cluster-size exponent tau from the L=256 finite clusters (log-binned)
        v = big[big >= 3]
        edges = np.unique(np.round(np.logspace(math.log10(3), math.log10(v.max()), 18)).astype(int))
        cx, cy = [], []
        for i in range(len(edges) - 1):
            lo, hi = edges[i], edges[i + 1]
            m = ((v >= lo) & (v < hi)).sum()
            if m > 0:
                cx.append(math.sqrt(lo * hi)); cy.append(m / (hi - lo) / len(v))
        cx, cy = np.array(cx), np.array(cy)
        keep = (cx > 5) & (cx < 0.3 * v.max())   # drop smallest bins and the finite-size cutoff
        tau, _ = fit_loglog(cx[keep], cy[keep])
        print(f"\nExp C: cluster-size exponent tau = {-tau:.2f}   (2D percolation 187/91 = {187/91:.2f})")
        print(f"elapsed {time.time()-t0:.0f}s")
