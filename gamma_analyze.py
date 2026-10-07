"""Finite-size-scaling analysis: extract the planar chase-escape exponents.

Reads the gamma-scaling CSV produced by gamma_scaling.py and estimates
(rho*, nu, beta, gamma) two independent ways.

  columns: L,N,rho,m,chi,binder,frac_contained,mean_contained,p_runaway
  x = N_win/N ; m=<x> ; chi=N*Var(x) ; U=1-<x^4>/(3<x^2>^2)

Route A (percolation FSS):
  * rho*     : average Binder-cumulant crossing of adjacent sizes (U curves cross
               at the critical point, ~size-independent).
  * gamma/nu : log-log slope of chi_max(L) vs L.
  * nu       : grid-search data collapse of chi.
  * beta/nu  : log-log slope of m(rho*) vs L.
  * gamma = (gamma/nu)*nu ; hyperscaling 2 beta/nu + gamma/nu ~ d = 2.

Route B (theory's literal gamma, Thm. "Critical divergence"):
  <N_win | contained> ~ (rho* - rho)^{-gamma} as rho -> rho*- ; slope of
  log(mean_contained) vs log(rho* - rho) in the subcritical window, per L.

Run: `python gamma_analyze.py [csv]` from the repo root.
"""
from __future__ import annotations
import sys
import numpy as np

CSV = sys.argv[1] if len(sys.argv) > 1 else "results_gamma/gamma-scaling.csv"


def load(path):
    cols = {}
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith("#") or ln.startswith("L,"):
                continue
            p = ln.split(",")
            L = int(p[0])
            d = cols.setdefault(L, {k: [] for k in
                                    ("rho", "m", "chi", "U", "fc", "mc", "pr")})
            d["rho"].append(float(p[2])); d["m"].append(float(p[3]))
            d["chi"].append(float(p[4])); d["U"].append(float(p[5]))
            d["fc"].append(float(p[6])); d["mc"].append(float(p[7]))
            d["pr"].append(float(p[8]))
    for L in cols:
        for k in cols[L]:
            cols[L][k] = np.array(cols[L][k])
        o = np.argsort(cols[L]["rho"])
        for k in cols[L]:
            cols[L][k] = cols[L][k][o]
    return cols


def binder_crossings(by, sizes):
    """rho where adjacent-size Binder curves cross."""
    xs = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        ra, rb = by[a]["rho"], by[b]["rho"]
        grid = np.linspace(max(ra.min(), rb.min()), min(ra.max(), rb.max()), 400)
        Ua = np.interp(grid, ra, by[a]["U"])
        Ub = np.interp(grid, rb, by[b]["U"])
        diff = Ua - Ub
        sign = np.sign(diff)
        idx = np.where(np.diff(sign) != 0)[0]
        for i in idx:
            # linear interpolation of the zero crossing
            x0, x1 = grid[i], grid[i + 1]
            d0, d1 = diff[i], diff[i + 1]
            if d1 != d0:
                xs.append(x0 - d0 * (x1 - x0) / (d1 - d0))
    return xs


def collapse_residual(by, sizes, rho_c, nu, gnu):
    xs, ys = [], []
    for L in sizes:
        xs.append((by[L]["rho"] - rho_c) * L ** (1.0 / nu))
        ys.append(by[L]["chi"] * L ** (-gnu))
    lo = max(x.min() for x in xs); hi = min(x.max() for x in xs)
    if hi <= lo:
        return np.inf
    grid = np.linspace(lo, hi, 50)
    curves = [np.interp(grid, np.sort(x), y[np.argsort(x)]) for x, y in zip(xs, ys)]
    curves = np.array(curves)
    denom = np.abs(curves.mean(axis=0)) + 1e-12
    return float(np.mean((curves.std(axis=0) / denom) ** 2))


def route_b(by, sizes, rho_peak):
    """Theory's literal gamma: the UNCONDITIONED mean over-spend diverges as
    <N_win> = m*N ~ (rho*(L) - rho)^{-gamma} in the subcritical window where almost
    nothing runs away (p_runaway small, so no truncation). Each size uses its own
    finite-size pseudo-critical point rho*(L) = argmax_rho chi."""
    print("== Route B: subcritical divergence of mean over-spend ==")
    gammas = []
    for L, rc_L in zip(sizes, rho_peak):
        rho, m, pr, N = by[L]["rho"], by[L]["m"], by[L]["pr"], (L * L)
        mean_nwin = m * N
        # subcritical, clean (p_runaway small), positive signal, below this size's peak
        sel = (rho < rc_L - 0.005) & (pr < 0.15) & (mean_nwin > 1)
        if sel.sum() >= 4:
            t = np.log(rc_L - rho[sel])
            y = np.log(mean_nwin[sel])
            slope = np.polyfit(t, y, 1)[0]
            g = -slope
            gammas.append(g)
            print(f"  L={L:4d}  rho*(L)={rc_L:.3f}  pts={sel.sum():2d}  gamma_B={g:.3f}")
    if gammas:
        print(f"  -> Route B gamma ~ {np.mean(gammas):.3f} +/- {np.std(gammas):.3f}\n")
    else:
        print("  (insufficient clean subcritical points; widen sweep downward)\n")
    return gammas


def main():
    by = load(CSV)
    sizes = sorted(by)
    print(f"loaded {CSV}: sizes={sizes}, {len(by[sizes[0]]['rho'])} rho points\n")

    # peak scaling
    Ls, chimax, rho_peak = [], [], []
    for L in sizes:
        i = int(np.argmax(by[L]["chi"]))
        Ls.append(L); chimax.append(by[L]["chi"][i]); rho_peak.append(by[L]["rho"][i])
    Ls = np.array(Ls, float)
    gnu = float(np.polyfit(np.log(Ls), np.log(chimax), 1)[0])
    print("== susceptibility peaks ==")
    for L, rp, cm in zip(sizes, rho_peak, chimax):
        print(f"  L={L:4d}  argmax chi at rho={rp:.3f}  chi_max={cm:.4g}")
    print(f"  gamma/nu = {gnu:.3f}\n")

    # rho* from Binder crossings
    xs = binder_crossings(by, sizes)
    rho_c = float(np.median(xs)) if xs else float(np.mean(rho_peak))
    print("== Binder crossings ==")
    print(f"  crossings: {[f'{x:.4f}' for x in xs]}")
    print(f"  rho* = {rho_c:.4f}\n")

    # nu from chi collapse (given gamma/nu)
    best = (np.inf, None)
    for nu in np.arange(0.60, 3.01, 0.01):
        r = collapse_residual(by, sizes, rho_c, nu, gnu)
        if r < best[0]:
            best = (r, nu)
    resid, nu = best

    # beta/nu from m(rho*) vs L
    m_at = [float(np.interp(rho_c, by[L]["rho"], by[L]["m"])) for L in sizes]
    bnu = float(-np.polyfit(np.log(Ls), np.log(np.array(m_at) + 1e-12), 1)[0])

    gamma = gnu * nu
    beta = bnu * nu
    print("== Route A: FSS exponents ==")
    print(f"  rho*     = {rho_c:.4f}")
    print(f"  nu       = {nu:.3f}   (collapse residual {resid:.4g})")
    print(f"  gamma/nu = {gnu:.3f}   beta/nu = {bnu:.3f}")
    print(f"  gamma    = {gamma:.3f}")
    print(f"  beta     = {beta:.3f}")
    print(f"  hyperscaling 2 beta/nu + gamma/nu = {2*bnu + gnu:.3f}  (expect ~2)\n")

    gb = route_b(by, sizes, rho_peak)

    print("== headline ==")
    gb_s = f"{np.mean(gb):.2f}" if gb else "n/a"
    print(f"  planar gamma:  Route A (FSS) ~ {gamma:.2f}   Route B (contained) ~ {gb_s}")
    print(f"  vs mean-field / 1-D gamma = 1")
    print(f"  rho* ~ {rho_c:.3f}, nu ~ {nu:.2f}, beta ~ {beta:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
