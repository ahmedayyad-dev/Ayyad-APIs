"""
Porn Detection API client.

.. deprecated:: 0.9.0
    Use :mod:`ayyad_apis.nsfw_moderation` (:class:`NSFWModerationAPI`) instead.
"""

from .core import (
    PornDetectionAPI,
    DetectionError,
    APIResponseError,
    UploadError,
    VideoAnalysisConfig,
    ImageDetectionResult,
    VideoDetectionResult,
    VideoStats,
    VideoThresholds,
    VideoAnalysis,
    VideoSegment,
    UploadUrl,
)

__all__ = [
    "PornDetectionAPI",
    "DetectionError",
    "APIResponseError",
    "UploadError",
    "VideoAnalysisConfig",
    "ImageDetectionResult",
    "VideoDetectionResult",
    "VideoStats",
    "VideoThresholds",
    "VideoAnalysis",
    "VideoSegment",
    "UploadUrl",
]
