"""Training experiment package: the dirty-vs-clean data-quality A/B.

Layout
------
``dataset``
    Sample-list I/O plus the ``torch.utils.data.Dataset`` used by both arms.
``model``
    A small CNN (~0.3 M parameters), trained from scratch.
``train``
    Deterministic training/evaluation loop and the accuracy / macro-F1 metrics.
``experiment``
    Builds the corpus, the two training sets and the shared clean test set, runs
    three seeds per arm and prints the comparison table.

The package is intentionally *not* part of the installed wheel: it is an
experiment harness that reads a manifest and writes results, not library code the
service depends on. ``python training/experiment.py`` is the entry point;
``python -m framelake.cli train`` is a thin wrapper over the same functions.
"""

from __future__ import annotations

__all__ = ["dataset", "model", "train", "experiment"]
