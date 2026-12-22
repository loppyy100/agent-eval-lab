"""Reproducible evaluation of agent trajectories."""

from .compare import compare_methods
from .io import load_jsonl
from .metrics import episode_metrics, summarise
from .models import Episode, Step

__all__ = [
    "Episode",
    "Step",
    "compare_methods",
    "episode_metrics",
    "load_jsonl",
    "summarise",
]

__version__ = "0.1.0"
