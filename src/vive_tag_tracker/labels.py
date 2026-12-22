"""Compatibility alias for vive_tag_tracker.visualization.labels."""

import sys

from .visualization import labels as _module

sys.modules[__name__] = _module
