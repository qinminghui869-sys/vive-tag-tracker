"""Compatibility alias for vive_tag_tracker.tracking.detection."""

import sys

from .tracking import detection as _module

sys.modules[__name__] = _module
