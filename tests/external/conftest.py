"""Pytest configuration for the external camera test suite.

Registers the ``external`` marker (kept here, not in pyproject.toml, so the
shared config stays untouched) and provides the module fixtures that boot the
external harness. Without ``NV_EXTERNAL_E2E=1`` every test in this directory
skips, keeping the default suite green on machines without Go/network.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest
from harness import ExternalHarness, binaries_present, ports_free


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "external: boots the external camera tools (camfarm, onvif-go) plus "
        "NanoVision; slow, opt-in via NV_EXTERNAL_E2E=1 (see docs/EXTERNAL-TESTS.md)",
    )


def _external_enabled() -> bool:
    import os

    return bool(os.environ.get("NV_EXTERNAL_E2E"))


@pytest.fixture(scope="module")
def ext_harness() -> pytest.Generator[ExternalHarness]:
    """One booted harness per module; skips cleanly when it cannot run."""
    if not _external_enabled():
        pytest.skip("set NV_EXTERNAL_E2E=1 to run the external camera harness (slow, needs Go binaries)")
    ok, reason = binaries_present()
    if not ok:
        pytest.skip(reason)
    ok, reason = ports_free()
    if not ok:
        pytest.skip(reason)

    harness = ExternalHarness(workdir=Path(tempfile.mkdtemp(prefix="nv-ext-pytest-")))
    booted = False
    try:
        harness.start_camfarm()
        harness.start_vcam()
        harness.start_nanovision()
        booted = True
        yield harness
    finally:
        if booted:
            strays = []
            try:
                harness.stop_all()
                strays = harness.orphans()
            finally:
                shutil.rmtree(harness.workdir, ignore_errors=True)
            assert not strays, f"external harness left orphan processes: {strays}"
        else:
            harness.stop_all()
            shutil.rmtree(harness.workdir, ignore_errors=True)
