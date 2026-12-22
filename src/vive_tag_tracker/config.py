"""Compatibility alias for vive_tag_tracker.core.config."""

import sys

from .core import config as _module

sys.modules[__name__] = _module
