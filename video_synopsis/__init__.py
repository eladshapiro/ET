"""Video Synopsis package.

BriefCam-style time-multiplexed synopsis: many events composited onto a shared
drifting background, each tube time-shifted to pack tightly while avoiding
pixel-time collisions.

Stage 1 entry point: make_video_synopsis.py (CLI).
"""

from video_synopsis.tubes import Tube, TubeFrame, load_tube, merge_tubes
from video_synopsis.background import (
    BackgroundTrack, CachedPlateBackground, ClipsBackgroundTrack,
    StaticClipBackground, build_averaged_plate,
)
from video_synopsis.scheduler import schedule, ScheduleEntry
from video_synopsis.alpha import rect_feather
from video_synopsis.compositor import (
    build_active_index, get_crop_cache, render_frame, render_synopsis,
)
from video_synopsis.pipeline import build_synopsis, build_tubes_from_events, SynopsisConfig
from video_synopsis.render import SynopsisPlayer

__all__ = [
    "Tube",
    "TubeFrame",
    "load_tube",
    "merge_tubes",
    "BackgroundTrack",
    "CachedPlateBackground",
    "ClipsBackgroundTrack",
    "StaticClipBackground",
    "build_averaged_plate",
    "schedule",
    "ScheduleEntry",
    "rect_feather",
    "render_synopsis",
    "render_frame",
    "build_active_index",
    "get_crop_cache",
    "build_synopsis",
    "build_tubes_from_events",
    "SynopsisConfig",
    "SynopsisPlayer",
]
