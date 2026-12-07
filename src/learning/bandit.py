"""Discounted Factorized LinUCB Bandit interface (full training deferred to Phase 3)."""

from __future__ import annotations

from typing import Sequence


def canonical_dataset_pair_key(dataset_ids: Sequence[str]) -> tuple[str, ...]:
    """Order-invariant canonical dataset signature covering 1..3 datasets (FIX-10)."""
    return tuple(sorted({str(d) for d in dataset_ids if d}))
