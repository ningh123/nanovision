"""One-call registration of every test-only plugin.

Called once from ``tests/conftest.py`` at session start so that, inside the
test process only, the product accepts ``synthetic`` / ``file`` cameras and
``analysis.model == "mock"``. The shipped package has no knowledge of any of
this (see ``docs/ARCHITECTURE.md`` § Testing).
"""

from __future__ import annotations

from .mock_detector import register_mock_detector
from .sources import register_test_source_kinds


def register_test_plugins() -> None:
    """Plug the synthetic/file sources and the mock detector into the product."""
    register_test_source_kinds()
    register_mock_detector()
