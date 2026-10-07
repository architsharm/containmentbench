# ContainmentBench

ContainmentBench is a pure-numpy benchmark that casts the chase-escape / competing-diffusion containment problem — a spreading "Red" process racing an interdicting "Blue" process — as a control problem across five network topologies (torus lattice, random-geometric graph, random-waypoint mobility, well-mixed, and Barabási–Albert scale-free). It ships the underlying stochastic dynamics, a suite of control tasks with a cost-normalized containment objective, a set of baseline mitigation and targeting policies, learned policies (cross-entropy-method control and a learned frontier targeter), and scripts that regenerate every figure and table in the accompanying paper, so the full dichotomy — contained below the critical speed ratio ρ\* ≈ 0.5, runaway above it — and the learned-vs-baseline comparisons are reproducible end to end.

## Install

Pure Python + numpy; no compiled extensions.

```bash
pip install -e .            # installs numpy
# optional extras:
pip install -e ".[rl]"      # gymnasium, for the ContainmentEnv / RL track (torch optional on top)
pip install matplotlib      # only to render the gamma finite-size-scaling figure
```

Requires Python ≥ 3.9. See `requirements.txt` for the dependency list.

## Quickstart / Validate

Confirm the install reproduces the two reference facts:

```bash
python -m containment_bench.validate
```

`validate` exits 0 on success. It reproduces:

- the single-agent `E[N_win] / ln N` law, flat at ≈ 1.09 = a/d across decades of N; and
- the 2-D lattice chase-escape transition at **ρ\* ≈ 0.5** — contained (microscopic over-spend) well below, runaway (macroscopic) well above.

The numpy dynamics are validated against an independent reference implementation; the check is self-contained and needs no external binary.

## Reproduce the paper

Each script writes its CSV(s) under the matching `results*` folder and prints a summary. Run them from the repo root.

| Command | Produces | Backs |
|---|---|---|
| `python -m containment_bench.run_reference` | `results/reference_dichotomy.csv` | The containment dichotomy and estimated ρ\* per topology (extends the lattice result to RGG and random-waypoint mobility) |
| `python -m containment_bench.run_benchmark` | `results/leaderboard.csv`, `results/RESULTS.md` | The policy leaderboard: baseline mitigation policies ranked by the cost-normalized objective, per task |
| `python -m containment_bench.train_rl` | `results_rl/learned_vs_baseline.csv`, `results_rl/curves.csv` | Learned (CEM) containment policy vs baselines, with training curves (Table 1) |
| `python -m containment_bench.errorbars` | `results_rl/errorbars.csv` | Per-seed mean ± 1 s.d. error bars for the rate-control comparison (Table 1) |
| `python -m containment_bench.run_targeter` | `results_targeter/targeter.csv`, `results_targeter/weights.txt` | Learned frontier targeter vs degree / frontier / random targeting on scale-free graphs |
| `python -m containment_bench.misinfo` | `results_misinfo/misinfo.csv` | Misinformation-vs-fact-check containment by targeted intervention on scale-free social graphs |
| `python gamma_scaling.py [quick]` | `results_gamma/gamma-scaling.csv` | Finite-size-scaling sweep for the planar critical exponent γ |
| `python gamma_analyze.py [csv]` | prints fitted (ρ\*, ν, β, γ) | Exponent estimates from the FSS sweep (two independent routes) |
| `python gamma_figure.py [csv] [out.pdf]` | `results_gamma/gamma-fss.pdf` | The 4-panel finite-size-scaling figure (requires matplotlib) |

Pre-computed CSVs for the camera-ready run are already checked in under `results/`, `results_rl/`, `results_targeter/`, and `results_misinfo/`.

## Package layout

| Module | What |
|---|---|
| `dynamics.py` | The chase-escape processes in numpy: single-agent (mean-field), well-mixed, and graph chase-escape |
| `topologies.py` | Adjacency lists: torus lattice, random-geometric graph, random-waypoint mobility snapshot |
| `metrics.py` | `N_win`, over-spent fraction, runaway probability (order parameter), containment AUC, cost-normalized objective |
| `env.py` | `ContainmentEnv` — a Gymnasium-style control environment for the RL track |
| `baselines.py` | Baseline mitigation policies (no-detect, max-detect, constant-rate, fixed-rate, reactive-front, random) |
| `agents.py` | Linear control policy and a cross-entropy-method (CEM) trainer / rollout objective |
| `tasks.py` | Task definitions and the default task suite (topology × parameters) |
| `train_rl.py` | Track B: train the CEM policy and compare to baselines |
| `errorbars.py` | Per-seed error bars for the rate-control comparison |
| `targeter.py` | Learned frontier targeter (CEM over degree / frontier / red / bias features) |
| `run_targeter.py` | Train the targeter and compare to heuristic targeting rules |
| `misinfo.py` | Track C: misinformation containment as targeted chase-escape on scale-free graphs |
| `validate.py` | Reproduces the two reference facts (ln N law and the ρ\* ≈ 0.5 lattice transition) |
| `run_benchmark.py` | Run the policy leaderboard and emit `RESULTS.md` |
| `run_reference.py` | Reproduce and extend the containment dichotomy across topologies |
| `__init__.py` | Package exports |

Top-level `gamma_scaling.py`, `gamma_analyze.py`, and `gamma_figure.py` handle the planar critical-exponent (γ) finite-size-scaling study.

## Paper & technical report

The benchmark accompanies the paper *"Topology-Dependent Containment of Chase-Escape Spreading: A Benchmark and Learned Targeting Policies"* (Complex Networks 2026; Springer, Studies in Computational Intelligence). The published version is available via Springer.

- **`paper/bearer-token-containment.pdf`** — the foundational technical report that derives the underlying chase-escape containment theory (the ln N law, the critical dichotomy, and the open planar exponent γ). This is reference [1] of the paper.

## Citation

```bibtex
@inproceedings{sharma2026containment,
  author    = {Archit Sharma},
  title     = {Topology-Dependent Containment of Chase-Escape Spreading:
               A Benchmark and Learned Targeting Policies},
  booktitle = {Complex Networks 2026},
  series    = {Studies in Computational Intelligence},
  publisher = {Springer},
  year      = {2026}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE). Copyright 2026 Archit Sharma.
