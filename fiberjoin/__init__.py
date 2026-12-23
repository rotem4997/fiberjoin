"""fiberjoin: match papyrus patches across a gap by their fibre pattern."""
from .core import Params, describe, compare, rank
from .segment import Segment

__version__ = "0.3.0"
__all__ = ["Params", "Segment", "describe", "compare", "rank"]
