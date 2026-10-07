"""ContainmentBench — a benchmark for containment / mitigation policies on
competing-diffusion (chase-escape) processes. Pure numpy; the numpy dynamics are
validated against an independent reference implementation via
`python -m containment_bench.validate`.
"""
from . import dynamics, topologies, metrics  # noqa: F401

__all__ = ["dynamics", "topologies", "metrics"]
__version__ = "0.0.1"
