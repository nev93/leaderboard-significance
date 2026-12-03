"""evalstats: paired, cluster-aware statistics for per-item evaluation results.

Main entry points:

- :func:`evalstats.paired.compare` picks the right paired test for two score vectors.
- :mod:`evalstats.cluster` gives stratified (fixed-cluster) and cluster-sample standard errors.
- :mod:`evalstats.power` gives minimum detectable effects and simulated power.
- :mod:`evalstats.ranks` gives simultaneous rank confidence sets.
- :mod:`evalstats.calibration` checks whether an error bar predicts held-out replication.
- :mod:`evalstats.reference` holds second, deliberately simple implementations (separately coded) used to
  cross-check the vectorised code.
"""

from evalstats.paired import PairedResult, compare, mcnemar_exact, paired_t, signflip_exact

__all__ = ["PairedResult", "compare", "mcnemar_exact", "paired_t", "signflip_exact"]
__version__ = "0.1.0.dev0"
