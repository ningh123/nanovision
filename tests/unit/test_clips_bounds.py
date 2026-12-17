"""ClipRecorder._jobs bound test.

Terminal (ready/failed) jobs beyond 200 are pruned oldest-first; pending
jobs are never dropped, and disk-backed clips still resolve via ``status``.
"""

from nanovision.config import Settings
from nanovision.media.clips import MAX_TRACKED_JOBS, ClipRecorder
from nanovision.models import Camera, Event, Rule

TERMINAL = ("ready", "failed")


def _recorder(tmp_path) -> ClipRecorder:
    return ClipRecorder(Settings(data_dir=tmp_path))


def _event(event_id: str) -> Event:
    return Event(id=event_id, type="intrusion", title="t", camera_id="cam", rule_id="r")


def test_jobs_map_bounded_after_many_schedules(tmp_path):
    recorder = _recorder(tmp_path)
    camera = Camera(id="cam", name="Cam", source_kind="synthetic", source_url="yard")
    rule = Rule(name="R", type="intrusion", camera_id="cam")
    for i in range(250):
        recorder.schedule(
            _event(f"ev-{i:04d}"), camera, rule, executor=None
        )  # no executor -> terminal failed
    assert len(recorder._jobs) <= MAX_TRACKED_JOBS, "the job map must stay bounded at 200"
    # Oldest entries are gone; the newest survive.
    assert "ev-0000" not in recorder._jobs
    assert "ev-0249" in recorder._jobs


def test_pending_jobs_never_pruned(tmp_path):
    recorder = _recorder(tmp_path)
    # Manually create pending jobs (no executor available in unit context).
    with recorder._lock:
        for i in range(220):
            recorder._jobs[f"pend-{i:04d}"] = {
                "state": "pending",
                "path": None,
                "detail": "",
                "future": None,
            }
        recorder._prune_jobs_locked()
    assert len(recorder._jobs) == 220, "pending jobs must never be pruned"
    assert all(job["state"] == "pending" for job in recorder._jobs.values())


def test_prune_frees_room_for_new_terminal_jobs(tmp_path):
    recorder = _recorder(tmp_path)
    camera = Camera(id="cam", name="Cam", source_kind="synthetic", source_url="yard")
    rule = Rule(name="R", type="intrusion", camera_id="cam")
    for i in range(MAX_TRACKED_JOBS):
        recorder.schedule(_event(f"old-{i:04d}"), camera, rule, executor=None)
    assert len(recorder._jobs) <= MAX_TRACKED_JOBS
    # Scheduling more terminal jobs keeps the map at the cap while the newest
    # keep landing.
    for i in range(10):
        recorder.schedule(_event(f"new-{i:02d}"), camera, rule, executor=None)
    assert len(recorder._jobs) <= MAX_TRACKED_JOBS
    assert "new-09" in recorder._jobs
    assert all(job["state"] in TERMINAL for job in recorder._jobs.values())
