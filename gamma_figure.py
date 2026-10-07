"""Finite-size-scaling figure for the planar chase-escape exponent.

Reads the fss CSV and the exponents (recomputed here for a self-contained figure)
and writes a 4-panel PDF:
  (a) order parameter m(rho) for each L
  (b) susceptibility chi(rho) for each L (peak locates rho*, height ~ L^{gamma/nu})
  (c) Binder cumulant U(rho) for each L (curves cross at rho*)
  (d) susceptibility data collapse: chi L^{-gamma/nu} vs (rho-rho*) L^{1/nu}

Run: `python gamma_figure.py [csv] [out.pdf]` from the repo root.
"""
from __future__ import annotations
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CSV = sys.argv[1] if len(sys.argv) > 1 else "results_gamma/gamma-scaling.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results_gamma/gamma-fss.pdf"

# imported estimates are recomputed by gamma_analyze; here we re-derive the few we
# need for the collapse panel so the figure stands alone.
from gamma_analyze import load, binder_crossings, collapse_residual  # noqa: E402


def main():
    by = load(CSV)
    sizes = sorted(by)
    # gamma/nu from chi peaks
    Ls = np.array(sizes, float)
    chimax = np.array([by[L]["chi"].max() for L in sizes])
    gnu = float(np.polyfit(np.log(Ls), np.log(chimax), 1)[0])
    xs = binder_crossings(by, sizes)
    rho_c = float(np.median(xs)) if xs else float(
        np.mean([by[L]["rho"][np.argmax(by[L]["chi"])] for L in sizes]))
    best = (np.inf, None)
    for nu in np.arange(0.60, 2.01, 0.01):
        r = collapse_residual(by, sizes, rho_c, nu, gnu)
        if r < best[0]:
            best = (r, nu)
    nu = best[1]
    gamma = gnu * nu

    cmap = plt.cm.viridis(np.linspace(0.15, 0.85, len(sizes)))
    fig, ax = plt.subplots(2, 2, figsize=(9.2, 7.0))

    for L, c in zip(sizes, cmap):
        ax[0, 0].plot(by[L]["rho"], by[L]["m"], "-o", ms=3, color=c, label=f"L={L}")
        ax[0, 1].plot(by[L]["rho"], by[L]["chi"], "-o", ms=3, color=c, label=f"L={L}")
        ax[1, 0].plot(by[L]["rho"], by[L]["U"], "-o", ms=3, color=c, label=f"L={L}")
        x = (by[L]["rho"] - rho_c) * L ** (1.0 / nu)
        y = by[L]["chi"] * L ** (-gnu)
        ax[1, 1].plot(x, y, "-o", ms=3, color=c, label=f"L={L}")

    ax[0, 0].set(xlabel=r"$\rho=\lambda_r/\lambda_b$", ylabel=r"order parameter $m=\langle N_{\rm win}\rangle/N$",
                 title="(a) order parameter")
    ax[0, 1].set(xlabel=r"$\rho$", ylabel=r"susceptibility $\chi=N\,{\rm Var}(x)$",
                 title=f"(b) susceptibility  ($\\gamma/\\nu={gnu:.2f}$)")
    ax[1, 0].set(xlabel=r"$\rho$", ylabel=r"Binder $U=1-\langle x^4\rangle/3\langle x^2\rangle^2$",
                 title=f"(c) Binder crossing  ($\\rho^*={rho_c:.3f}$)")
    ax[1, 0].axvline(rho_c, ls="--", lw=0.8, color="0.4")
    ax[1, 1].set(xlabel=r"$(\rho-\rho^*)\,L^{1/\nu}$", ylabel=r"$\chi\,L^{-\gamma/\nu}$",
                 title=f"(d) collapse  ($\\nu={nu:.2f}$, $\\gamma={gamma:.2f}$)")
    for a in ax.flat:
        a.legend(fontsize=7, frameon=False)
        a.grid(alpha=0.25)
    fig.suptitle(
        f"Planar chase-escape FSS:  $\\rho^*={rho_c:.3f}$, $\\nu={nu:.2f}$, "
        f"$\\gamma={gamma:.2f}$  (vs mean-field/1-D $\\gamma=1$)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(OUT)
    print(f"wrote {OUT}  (rho*={rho_c:.3f}, nu={nu:.2f}, gamma/nu={gnu:.2f}, gamma={gamma:.2f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
