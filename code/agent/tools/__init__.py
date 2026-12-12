"""Deterministic data layer and investigation tools for the campaign agent."""

from .data_layer import DataStore
from .performance import (
    query_performance,
    get_ab_test,
    get_video_segments,
    peer_benchmark,
)
from .calc import calc_metrics, evaluate_secondary_limit, calc_test_feasibility
from .creative import inspect_creative

__all__ = [
    "DataStore",
    "query_performance",
    "get_ab_test",
    "get_video_segments",
    "peer_benchmark",
    "calc_metrics",
    "evaluate_secondary_limit",
    "calc_test_feasibility",
    "inspect_creative",
]
