"""Small CPU exercise on generated signals. See the bilingual guides."""

from .experiment import fit, generate, measure, run
from .metrics import coverage, credit2, decide, octet, quartet, summarize

__all__ = [
    "coverage",
    "credit2",
    "decide",
    "fit",
    "generate",
    "measure",
    "octet",
    "quartet",
    "run",
    "summarize",
]
