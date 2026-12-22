"""Compatibility alias for vive_tag_tracker.data.dataset."""

import sys

from .data import dataset as _module

sys.modules[__name__] = _module
