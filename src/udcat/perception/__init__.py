"""Classical computer-vision observation sources."""

from udcat.perception.candidates import generate_candidates
from udcat.perception.features import appearance_score
from udcat.perception.segmentation import segment_red

__all__ = ["appearance_score", "generate_candidates", "segment_red"]
