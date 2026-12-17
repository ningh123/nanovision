"""helpers/bench.py smoke test: the --quick path runs green end to end.

Runs the real in-process benchmark (4 synthetic test cameras, 10 s
measurement) so CI catches engine throughput regressions; must finish well
under 60 s and exit 0. Also pins the dispatch-aware target helper's
arithmetic.
"""

import pytest

from helpers import bench


def test_dispatch_aware_target_accounts_for_poll_quantum():
    # 8 fps target (125 ms period) rounds up to the 150 ms poll boundary.
    assert bench.dispatch_aware_target(8.0, 15.0, 0.05) == pytest.approx(1.0 / 0.15)
    # High targets clamp to analysis_max_fps (15 fps = 66.7 ms period rounds
    # up to a 100 ms boundary -> 10 fps achievable).
    assert bench.dispatch_aware_target(60.0, 15.0, 0.05) == pytest.approx(10.0)
    # A period exactly on a poll boundary stays there.
    assert bench.dispatch_aware_target(10.0, 15.0, 0.05) == pytest.approx(10.0)


def test_bench_quick_runs_green():
    exit_code = bench.run_bench(
        cameras=4,
        workers=1,
        seconds=10.0,
        model="mock",
        quiet=True,
    )
    assert exit_code == 0, "bench --quick must pass on healthy hardware"
