"""fiberjoin: match papyrus patches across a gap by their fibre pattern."""
import os as _os
import sys as _sys

if _sys.argv[1:2] == ["patches"]:  # before numpy starts: every worker is busy itself, and more threads only get in each other's way
    for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        _os.environ.setdefault(_name, "1")

from .core import Params, describe, compare, rank
from .segment import Segment

__version__ = "0.8.0"
__all__ = ["Params", "Segment", "describe", "compare", "rank"]
