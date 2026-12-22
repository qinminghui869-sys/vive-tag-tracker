"""Compatibility alias for vive_tag_tracker.pipeline.hand_overlay."""

import sys

from .pipeline import hand_overlay as _module

sys.modules[__name__] = _module
