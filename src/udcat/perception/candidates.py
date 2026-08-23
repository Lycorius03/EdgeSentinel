"""Generate multi-candidate observations from a classical CV mask."""

from typing import Mapping, Optional, Sequence

import numpy as np

from udcat.association import Candidate
from udcat.perception.sources import ColorSource


def generate_candidates(
    image_bgr: np.ndarray,
    config: Mapping[str, object],
    min_area: int = 50,
) -> list[Candidate]:
    """Extract external connected components as candidate observations.

    Backward-compatible wrapper around the L1 color source: HSV segmentation
    followed by connected-component extraction, sorted by area descending.
    """
    cfg = dict(config)
    if "cv_supplement" not in cfg:
        cfg = {"cv_supplement": cfg}
    levels = dict(cfg.get("perception", {}).get("levels", {}))
    l1 = dict(levels.get("l1_color", {}))
    l1.setdefault("min_area", min_area)
    levels["l1_color"] = l1
    cfg = {**cfg, "perception": {**cfg.get("perception", {}), "levels": levels}}
    return ColorSource(cfg).detect(image_bgr)
