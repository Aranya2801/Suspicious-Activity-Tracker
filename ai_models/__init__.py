"""Core detection / tracking / behaviour analysis code.

Nothing in here imports the web backend, so it can be used on its own
(experiments/ and scripts/ only depend on this package).
"""

from ai_models.types import Detection, Event, TrackState

__all__ = ["Detection", "Event", "TrackState"]
__version__ = "0.2.0"
