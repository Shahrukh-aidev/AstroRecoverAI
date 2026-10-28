"""Retransmission request policies. Live policies must not use ground-truth pixels."""
from __future__ import annotations
from collections.abc import Mapping, Iterable


def request_all_missing(missing_ids: Iterable[int]) -> set[int]:
    """Correctness baseline: request every missing chunk."""
    return set(missing_ids)


def request_top_uncertainty(missing_ids: Iterable[int], scores: Mapping[int, float],
                            budget: int) -> set[int]:
    """Request up to `budget` missing chunks with the highest supplied uncertainty score.

    Scores must be produced from receiver-visible information only. Missing score entries
    are assigned negative infinity, so the caller should generally provide all scores.
    Ties are resolved by chunk ID for deterministic experiments.
    """
    missing = set(missing_ids)
    if budget < 0:
        raise ValueError("budget cannot be negative")
    ranked = sorted(missing, key=lambda chunk_id: (-float(scores.get(chunk_id, float('-inf'))),
                                                   chunk_id))
    return set(ranked[:budget])
