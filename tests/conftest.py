"""Root pytest configuration.

Puts ``tests/`` on ``sys.path`` (so every suite can ``import helpers``) and
plugs the test-only synthetic/file frame sources plus the ground-truth mock
detector into the product's plugin seams for the whole session. The product
itself ships only ``rtsp`` and ``onvif`` cameras; see ``helpers/registration.py``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
if str(_TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_DIR))

from helpers.registration import register_test_plugins  # noqa: E402

register_test_plugins()
