"""Compatibility alias for vive_tag_tracker.core.geometry."""

import sys

from .core import geometry as _module

sys.modules[__name__] = _module
