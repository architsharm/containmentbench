"""Finite-size-scaling measurement of the planar chase-escape containment exponent.

Theory (technical report paper/bearer-token-containment.pdf, Thm. "Critical divergence"):
the contained over-spend diverges as  N_win ~ (s_D - s_A)^{-gamma}  as the speed
ratio approaches criticality. In the mean-field / 1-D class gamma = 1 (exact). The
planar value on Z^2 is OPEN and is the theory's sharpest quantitative target: planar
competing growth sits in a different universality class, so gamma != 1 is expected.

We measure it by standard percolation-style finite-size scaling of the over-spent
count N_win on the torus lattice, treating:
  * order parameter        m(L, rho) = <N_win> / N          (N = L^2)
  * susceptibility         chi(L, rho) = Var(N_win) / N
  * control parameter      rho = lr/lb,  critical point rho* ~ 0.49
At criticality  chi_max(L) ~ L^{gamma/nu}  and  m(rho*, L) ~ L^{-beta/nu}; a data
collapse of chi across L fixes (rho*, nu), and then gamma = (gamma/nu) * nu.

Writes raw per-(L,rho) statistics to results_gamma/gamma-scaling.csv and prints
the fitted exponents. Runs are confined to rho <= RHO_MAX (contained / near-critical
side), where clusters stay well below N so the sweep is cheap.

Run: `python gamma_scaling.py [quick]`  from the repo root.
"""
from __future__ import annotations
import sys
import os
import numpy as np
from containment_bench import dynamics as dyn
from containment_bench import topologies as topo

OUT = os.path.join(os.path.dirname(__file__), "results_gamma", "gamma-scaling.csv")

QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"

if QUICK:
    SIZES = [48, 64, 96]
    RHOS = np.round(np.arange(0.38, 0.525, 0.01), 3)
    TRIALS = 200
else:
    SIZES = [64, 96, 128, 160, 192]
    RHOS = np.round(np.arange(0.38, 0.531, 0.005), 3)
    TRIALS = 600

SEED = 42


def run_point(L: int, rho: float, trials: int) -> np.ndarray:
    """Return array of N_win values over `trials` runs on an L x L torus."""
    nb, meta = topo.torus_lattice(L)
    origin = (L // 2) * L + L // 2
    out = np.empty(trials)
    for t in range(trials):
        # distinct, reproducible stream per (L, rho, t)
        key = (L << 20) ^ (int(round(rho * 1000)) << 4) ^ t
        out[t] = dyn.chase_escape(nb, rho, 1.0, dyn._rng(SEED, key), origin)
    return out


def main() -> int:
    rows = []
    print(f"# FSS gamma sweep: sizes={SIZES} rhos=[{RHOS[0]}..{RHOS[-1]}] trials={TRIALS}")
    header = "L,N,rho,m,chi,mean_Nwin,var_Nwin,p_runaway"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write("# planar chase-escape finite-size scaling (over-spent count N_win)\n")
        f.write(f"# trials={TRIALS} seed={SEED}; m=<Nwin>/N, chi=Var(Nwin)/N, rho*=lr/lb\n")
        f.write(header + "\n")
        for L in SIZES:
            N = L * L
            for rho in RHOS:
                nw = run_point(L, float(rho), TRIALS)
                m = nw.mean() / N
                chi = nw.var() / N
                p_run = float((nw / N > 0.05).mean())
                row = (L, N, float(rho), m, chi, float(nw.mean()), float(nw.var()), p_run)
                rows.append(row)
                f.write(f"{L},{N},{rho:.3f},{m:.6e},{chi:.6e},{nw.mean():.4f},{nw.var():.4f},{p_run:.4f}\n")
                f.flush()
            print(f"  L={L:4d} done ({len(RHOS)} rho points)")
    print(f"# wrote {OUT}")
    analyze(rows)
    return 0


def analyze(rows):
    import numpy as np
    arr = {}
    for (L, N, rho, m, chi, mn, vr, pr) in rows:
        arr.setdefault(L, []).append((rho, m, chi))
    sizes = sorted(arr)
    print("\n== susceptibility peaks (chi_max ~ L^{gamma/nu}) ==")
    Ls, chimax, rho_star_L = [], [], []
    for L in sizes:
        pts = sorted(arr[L])
        rho_a = np.array([p[0] for p in pts])
        chi_a = np.array([p[2] for p in pts])
        i = int(np.argmax(chi_a))
        Ls.append(L); chimax.append(chi_a[i]); rho_star_L.append(rho_a[i])
        print(f"  L={L:4d}  rho*(L)={rho_a[i]:.3f}  chi_max={chi_a[i]:.4g}")
    Ls = np.array(Ls, float); chimax = np.array(chimax)
    if len(Ls) >= 2:
        slope_gn, _ = np.polyfit(np.log(Ls), np.log(chimax), 1)
        print(f"  -> gamma/nu = {slope_gn:.3f}  (log-log slope of chi_max vs L)")
    # rho* extrapolation: rho*(L) = rho* + a L^{-1/nu}
    print("\n== critical point (rho*(L) drift) ==")
    print(f"  rho*(L): {[f'{r:.3f}' for r in rho_star_L]}  -> rho*(inf) approx {rho_star_L[-1]:.3f}")
    print("\nNOTE: full (nu, beta, gamma) come from the collapse in gamma_analyze.py;")
    print("this in-run fit gives gamma/nu and a first rho* estimate.")


if __name__ == "__main__":
    sys.exit(main())
