"""Top-level lazy imports.

We don't eagerly load `imm_bot_sort` here because it pulls in OpenCV (used
by `gmc`); the IMM filter itself is OpenCV-free, so unit tests can import
`trackers.imm_filter` without OpenCV being installed.
"""

from .imm_filter import IMMFilter, chi2inv95
from .basetrack import BaseTrack, TrackState

__all__ = [
    "IMMFilter",
    "chi2inv95",
    "BaseTrack",
    "TrackState",
]


def __getattr__(name):
    """Lazy access to BoTSORT/STrack: only imports cv2 when needed."""
    if name in {"BoTSORT", "STrack", "BoTSORTArgs"}:
        from . import imm_bot_sort

        return getattr(imm_bot_sort, name)
    if name in {"TrackletStitcher"}:
        from . import stitcher

        return getattr(stitcher, name)
    if name in {"ROIFeedback"}:
        from . import roi_feedback

        return getattr(roi_feedback, name)
    if name in {"TiledYolo", "SmartTiledYolo"}:
        from . import tiled_inference

        return getattr(tiled_inference, name)
    if name in {"EnsembleDetector", "weighted_box_fusion"}:
        from . import ensemble

        return getattr(ensemble, name)
    if name in {"VisualDescriptor", "cosine_distance",
                "descriptor_cost_matrix", "fuse_iou_descriptor"}:
        from . import visual_descriptor

        return getattr(visual_descriptor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
