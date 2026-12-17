"""AnalysisEngine: the per-camera inference pipeline, its scheduler thread and
its analysis worker pool.

The daemon scheduler thread (``nv-analysis``) is a *dispatcher*: it walks the
enabled cameras every ~50 ms and submits each due camera's heavy tick to a
``ThreadPoolExecutor`` (``nv-analysis-w0..N``, sized by
``settings.analysis_workers``). Per-camera serialization is preserved: a
camera whose previous tick future is still running is skipped until it
finishes (natural from latest-frame semantics). With the default
``NV_ANALYSIS_WORKERS=1`` a single worker thread executes ticks strictly
sequentially — identical outcomes to the historical inline single-thread
path.

A tick (running on the camera's analysis worker thread):

1. pulls the latest frame from the capture slot (skips stale/duplicate frames),
2. runs the detector + tracker (GPU devices serialize model forward passes
   through a shared lock when workers > 1; JPEG encode/annotate/rules stay
   parallel),
3. runs the camera's configured analysis stages (multi-stage inference,
   ``nanovision.inference.stages``), attaching stage labels to tracks,
4. builds a :class:`~nanovision.models.DetectionFrame` (kept for the API),
5. evaluates rules (lazy-imported ``nanovision.rules.engine``),
6. invokes registered post-tick hooks (ReID collector contract) — after
   the rule tick, so rule evaluation can never delay or block hooks,
7. annotates the frame and pushes JPEGs to the StreamHub (the raw no-overlay
   encode is throttled to ~2 fps while no raw MJPEG client is attached),
8. feeds the frame into the ClipRecorder ring buffer (cheap, exception-guarded),
9. persists/publishes raised and ended events, writes snapshot evidence and
   submits post-event clip assembly to the action executor,
10. publishes throttled ``detections`` and ``stream.stats`` messages.

Post-tick hooks (ReID collector contract): consumers such as ReID get
CLEAN decoded frames through ``register_post_tick`` — the cheapest existing
point where decoded frames pass per camera. It adds no second decode and no
second camera connection, and inherits the hook's exception guarding and
per-camera serialization. The hook is documented at
:meth:`AnalysisEngine.register_post_tick`; capture-path alternatives
(``CaptureManager._on_frame``) were rejected because they run in the
capture hot path at full source fps and would need a new callback
parameter threaded through ``CaptureManager``. There is no continuous
recording (long-term video lives on an external NVR).

Capture lifecycle (threads) is owned by ``nanovision.cameras.source``'s
CaptureManager, wired here with a status callback. Every per-camera step is
exception-guarded: one bad camera never kills the scheduler or other cameras.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from nanovision.clock import iso, now_unix
from nanovision.inference.annotator import TRAIL_MAX_POINTS, Annotator
from nanovision.inference.detector import DetectionError, DetectorLoadError, build_detector
from nanovision.inference.device import (
    device_display_name,
    device_forward_lock,
    resolve_torch_device,
)
from nanovision.inference.stages import StageConfigError, StageExecutor, StageRuntime
from nanovision.inference.tracker import build_tracker
from nanovision.media.clips import ClipRecorder
from nanovision.models import Camera, DetectionFrame, Track

logger = logging.getLogger(__name__)

SCHEDULER_POLL_SECONDS = 0.05
FRAME_STALE_SECONDS = 2.0
RULES_REFRESH_SECONDS = 2.0
ALARM_MEMORY_SECONDS = 2.0
DETECTIONS_MSG_MIN_INTERVAL = 0.2
#: Trail length; the annotator draws at most this many points per track
#: (single source of truth shared with the pipeline deque).
TRAIL_MAX_POINTS = TRAIL_MAX_POINTS
STOP_JOIN_TIMEOUT = 3.0
#: Cadence of the no-frame health tick (seconds). While a camera produces no
#: fresh frames (outage), the rule engine is still driven — with empty tracks
#: and ``camera_online`` from the capture manager — so health families such
#: as ``camera_offline`` can fire and clear during real outages. Detection
#: rules simply see "no tracks", matching the reality of a dead feed.
HEALTH_TICK_MIN_INTERVAL = 1.0
#: Minimum interval between ``stream.stats`` messages per camera (seconds).
STREAM_STATS_MIN_INTERVAL = 1.0
#: Exponential moving average factor for encode/stream timing EMAs.
TIMING_EMA_ALPHA = 0.3
#: How long a failing post-tick callback waits before its warning repeats.
POST_TICK_WARN_INTERVAL = 60.0
#: Cap on the runtime-block table: the pipeline keeps the
#: latest ``runtime_blocked`` record per rule id so W3 can surface it via
#: ``GET /rules/{id}``; bounded against churn.
RUNTIME_BLOCKS_MAX = 512
#: Upper bound for rule-configured clip post-event windows (seconds).
MAX_CLIP_POST_SECONDS = 30.0
#: When no raw MJPEG client is attached, the raw (no-overlay) JPEG is
#: re-encoded at most every 2 / RAW_ENCODE_MIN_INTERVAL frames per second
#: so the raw snapshot endpoint stays reasonably fresh without paying an
#: extra encoder pass on every tick. With raw clients attached it always
#: encodes.
RAW_ENCODE_MIN_INTERVAL = 0.5


def detections_payload(dframe: DetectionFrame, tracks: list[Track]) -> dict[str, Any]:
    """WebSocket ``detections`` payload for one tick.

    Stage labels ride along per track (``"labels"``) only when non-empty so
    the payload stays back-compatible for consumers predating stages.
    """
    payload_tracks: list[dict[str, Any]] = []
    for t in tracks:
        entry: dict[str, Any] = {
            "track_id": t.track_id,
            "label": t.label,
            "bbox": list(t.bbox),
            "confidence": round(t.confidence, 4),
        }
        if t.labels:  # back-compat: absent unless stage labels attached
            entry["labels"] = {stage: list(labels) for stage, labels in t.labels.items()}
        payload_tracks.append(entry)
    return {
        "type": "detections",
        "camera_id": dframe.camera_id,
        "seq": dframe.seq,
        "ts": dframe.ts,
        "tracks": payload_tracks,
        "fps": dframe.fps,
    }


def raw_encode_due(raw_clients: int, last_raw_ts: float, now: float, min_interval: float = RAW_ENCODE_MIN_INTERVAL) -> bool:
    """Decide whether this tick should encode the raw (no-overlay) JPEG.

    Raw MJPEG clients always get a fresh encode; otherwise the raw frame is
    refreshed only when the cached copy is at least ``min_interval`` old
    (``last_raw_ts`` 0.0 means "never encoded" and is always due).
    """
    if raw_clients > 0:
        return True
    return (now - last_raw_ts) >= min_interval


class _CameraRuntime:
    """Per-camera pipeline state.

    Only the camera's own analysis worker touches per-tick fields (per-camera
    serialization); shared engine structures are guarded by the engine lock.
    """

    __slots__ = (
        "camera",
        "next_due",
        "last_seq",
        "last_tick_wall",
        "fps_inference",
        "detector",
        "detector_key",
        "tracker",
        "rules",
        "rules_loaded_at",
        "last_msg_ts",
        "trails",
        "alarms",
        "last_status_state",
        "last_status_detail",
        "annotated_jpeg",
        "annotated_ts",
        "last_raw_encode_ts",
        "stage_runtime",
        "last_stats_ts",
        "fps_stream",
        "encode_ms_ema",
        "last_health_ts",
    )

    def __init__(self, camera: Camera):
        self.camera = camera
        self.next_due = 0.0
        self.last_seq = -1
        self.last_tick_wall: float | None = None
        self.fps_inference = 0.0
        self.detector = None
        self.detector_key: tuple | None = None
        self.tracker = None
        self.rules: list = []
        self.rules_loaded_at = 0.0
        self.last_msg_ts = 0.0
        self.trails: dict[int, deque] = {}
        self.alarms: deque = deque()
        self.last_status_state: str | None = None
        self.last_status_detail: str | None = None
        self.annotated_jpeg = b""
        self.annotated_ts = 0.0
        self.last_raw_encode_ts = 0.0
        self.stage_runtime = StageRuntime()
        self.last_stats_ts = 0.0
        self.fps_stream = 0.0
        self.encode_ms_ema = 0.0
        self.last_health_ts = 0.0


class AnalysisEngine:
    """Threads capture -> detection -> tracking -> rules -> streaming together."""

    def __init__(
        self,
        settings,
        registry,
        rule_store,
        event_store,
        bus,
        stream_hub,
        action_runner=None,
        *,
        metric_sink=None,
    ):
        self._settings = settings
        self._registry = registry
        self._rule_store = rule_store
        self._event_store = event_store
        self._bus = bus
        self._stream_hub = stream_hub
        self._action_runner = action_runner
        # Metrics sink: built by the app lifespan (MetricsStore +
        # MetricSink) and forwarded verbatim to the RuleEngine; kept on the
        # engine for shutdown handling (sink flush/close).
        self.metric_sink = metric_sink

        self._lock = threading.RLock()
        self._runtimes: dict[str, _CameraRuntime] = {}
        self._latest: dict[str, DetectionFrame] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._executor: ThreadPoolExecutor | None = None
        # Analysis worker pool: the scheduler only dispatches; heavy tick
        # work runs here. Per-camera serialization is enforced via _inflight.
        self._pool: ThreadPoolExecutor | None = None
        self._inflight: dict[str, Future] = {}
        self._annotator = Annotator(settings)
        # Event clip recording (pre-event ring + post-event assembly). Cheap by
        # design and exception-guarded at every call site.
        self._clip_recorder = ClipRecorder(settings)

        requested, resolved = resolve_torch_device(settings)
        self._device_requested = requested
        self._device_resolved = resolved
        logger.info("inference device: requested=%s resolved=%s (%s)", requested, resolved, device_display_name(resolved))

        # Shared model-forward lock for non-CPU devices (MPS/CUDA forward
        # passes are not thread-safe across model instances). None on CPU.
        self._forward_lock = device_forward_lock(resolved)
        # Multi-stage inference executor (strict validation happens here; a
        # bad stage config surfaces as a camera error, never a crash).
        self._stages = StageExecutor(settings, resolved, forward_lock=self._forward_lock)

        # Post-tick hooks (ReID collector contract): invoked on the analysis
        # worker thread after the rule tick of every successful camera tick.
        self._post_ticks: list[Callable] = []
        self._post_tick_lock = threading.Lock()
        self._post_tick_warned_at: dict[int, float] = {}
        # Latest ``runtime_blocked`` record per rule id: rules that could
        # not run for an environmental reason (e.g. label_rule without its
        # stage configured). Guarded by the engine lock; ticks run on workers.
        self._runtime_blocks: dict[str, dict] = {}

        self._rule_engine = None
        self._rule_engine_missing = False
        self._capture = self._make_capture_manager()

    # -- wiring ---------------------------------------------------------------

    def _make_capture_manager(self):
        """Create the CaptureManager (parallel module); tolerate its absence."""
        try:
            from nanovision.cameras.source import CaptureManager
        except Exception as exc:
            logger.error("capture module unavailable (%s); cameras will not produce frames", exc)
            return None

        # Contract: CaptureManager(settings, on_status) where on_status is
        # invoked as (camera_id: str, state: str, detail: str) on transitions.
        try:
            return CaptureManager(self._settings, self._on_capture_status)
        except TypeError:
            return CaptureManager(self._settings, on_status=self._on_capture_status)

    def _on_capture_status(self, camera_id: str, state: str, detail: str) -> None:
        """Relay capture worker status transitions into the registry + bus."""
        if not camera_id:
            return
        try:
            if hasattr(self._registry, "set_status_stats"):
                self._registry.set_status_stats(camera_id, fps_capture=self._capture_fps(camera_id))
        except Exception as exc:
            logger.debug("set_status_stats unsupported for %s: %s", camera_id, exc)
        self._remember_status(camera_id, str(state or "offline"), str(detail or ""))
        try:
            self._registry.set_status(camera_id, str(state or "offline"), str(detail or ""))
        except Exception:
            logger.exception("failed to set status for camera %s", camera_id)
        camera = self._registry.get(camera_id)
        if camera is None:
            return
        payload = self._public_camera(camera)
        if payload is not None:
            self._bus.publish_threadsafe({"type": "camera.status", "camera": payload})

    def _capture_fps(self, camera_id: str) -> float:
        """Latest capture fps reported by the CaptureManager (0.0 when unknown)."""
        if self._capture is None:
            return 0.0
        try:
            stats = self._capture.stats(camera_id)
        except Exception:
            return 0.0
        if isinstance(stats, dict):
            try:
                return float(stats.get("fps_capture", 0.0) or 0.0)
            except (TypeError, ValueError):
                return 0.0
        return 0.0

    def _remember_status(self, cid: str, state: str, detail: str) -> None:
        rt = self._runtimes.get(cid)
        if rt is not None:
            rt.last_status_state = state
            rt.last_status_detail = detail

    def _public_camera(self, camera: Camera) -> dict | None:
        """Serialize a camera for the WebSocket ``camera.status`` payload.

        Prefers a ``registry.public_camera_dict`` method (id- or object-taking)
        and falls back to the module-level
        ``nanovision.cameras.registry.public_camera_dict(camera)``.
        """
        getter = getattr(self._registry, "public_camera_dict", None)
        if callable(getter):
            for arg in (camera, camera.id):
                try:
                    payload = getter(arg)
                except (KeyError, LookupError):
                    return None  # camera unknown to the registry
                except TypeError:
                    continue  # wrong arity; try the other call form
                except Exception:
                    logger.debug("public_camera_dict failed for camera %s", camera.id, exc_info=True)
                    return None
                if isinstance(payload, dict):
                    return payload
                if payload is not None:
                    return None  # unexpected shape; do not guess further
        try:
            from nanovision.cameras.registry import public_camera_dict as module_public
        except Exception:
            return None
        try:
            return module_public(camera)
        except Exception:
            logger.debug("module public_camera_dict failed for camera %s", camera.id, exc_info=True)
            return None

    # -- lifecycle ------------------------------------------------------------

    def start(self) -> None:
        """Create the rule engine + capture manager, sync cameras, start the scheduler."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()

        if self._rule_engine is None and not self._rule_engine_missing:
            try:
                from nanovision.rules.engine import RuleEngine

                try:
                    self._rule_engine = RuleEngine(metric_sink=self.metric_sink)
                except TypeError:
                    # Older rules engine without the metric_sink kwarg.
                    self._rule_engine = RuleEngine()
                logger.info("rule engine loaded")
            except ImportError as exc:
                self._rule_engine_missing = True
                logger.warning("rules engine not available (%s); rule evaluation disabled", exc)

        try:
            self._settings.ensure_dirs()
        except Exception:
            logger.exception("could not create data directories under %s", self._settings.data_dir)

        if self._capture is not None:
            try:
                self._capture.start()
            except Exception:
                logger.exception("capture manager start failed")

        try:
            for camera in self._registry.list():
                if camera.id in self._runtimes:
                    continue  # already added; avoid re-ensuring the capture worker
                self.camera_added(camera)
        except Exception:
            logger.exception("failed to sync cameras into the engine")

        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="nv-actions")
        if self._pool is None:
            workers = max(1, min(8, int(getattr(self._settings, "analysis_workers", 1) or 1)))
            self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nv-analysis-w")
            logger.info("analysis pool: %d worker thread(s)", workers)

        self._thread = threading.Thread(target=self._run, name="nv-analysis", daemon=True)
        self._thread.start()
        logger.info("analysis engine started (%d cameras)", len(self._runtimes))

    def stop(self) -> None:
        """Stop the scheduler, capture workers and the action executor."""
        self._stop.set()
        if self._capture is not None:
            try:
                self._capture.stop()
            except Exception:
                logger.exception("capture manager stop failed")
        thread = self._thread
        if thread is not None:
            thread.join(timeout=STOP_JOIN_TIMEOUT)
            if thread.is_alive():
                logger.warning("scheduler thread did not stop within %.1fs", STOP_JOIN_TIMEOUT)
        self._thread = None
        # Drain in-flight tick futures (bounded) at teardown to avoid a race
        # BEFORE the worker pool shuts down. A tick still running here may be
        # mid rule-listing / event write against the database, and the app
        # shutdown closes the DB immediately after this method — letting ticks
        # race db.close() raised "rule listing failed ..." exceptions with
        # rules silently falling back to []. Bounded so a stuck detector can
        # never hang shutdown; anything still running after the timeout is
        # cancelled with the pool below (same behavior as before the fix).
        self._drain_inflight(timeout=STOP_JOIN_TIMEOUT)
        # Let running clip assemblies land on disk before the executor tears
        # down and cancels whatever is still queued (bounded, never hangs).
        if self._clip_recorder is not None:
            try:
                self._clip_recorder.close(timeout=STOP_JOIN_TIMEOUT)
            except Exception:
                logger.exception("clip recorder shutdown failed")
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
            self._pool = None
        with self._lock:
            self._inflight.clear()
        self.clear_post_ticks()
        logger.info("analysis engine stopped")

    def close(self) -> None:
        """Release engine extensions that registered from outside (post-tick contract).

        Clears every registered post-tick hook; safe to call repeatedly.
        """
        self.clear_post_ticks()

    def _drain_inflight(self, timeout: float) -> None:
        """Bounded wait for the camera tick futures currently running.

        Used by ``stop`` so no tick can touch the database after the engine
        reports itself stopped (see the teardown-race fix in ``stop``).
        """
        with self._lock:
            futures = [f for f in self._inflight.values() if not f.done()]
        if not futures:
            return
        deadline = time.monotonic() + max(0.0, float(timeout))
        for future in futures:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                logger.warning("in-flight tick drain timed out; continuing shutdown")
                return
            try:
                future.result(timeout=remaining)
            except Exception:
                pass  # the tick's own failure path already logged it

    # -- camera lifecycle hooks -------------------------------------------------

    def camera_added(self, camera: Camera) -> None:
        """Register a camera; start its capture worker when enabled + always_on."""
        with self._lock:
            rt = self._runtimes.get(camera.id)
            if rt is None:
                rt = _CameraRuntime(camera)
                self._runtimes[camera.id] = rt
            else:
                rt.camera = camera
        if self._clip_recorder is not None:
            try:
                self._clip_recorder.configure_camera(
                    camera.id,
                    fps=min(max(camera.analysis.target_fps, 0.1), max(self._settings.analysis_max_fps, 0.1)),
                    ring_seconds=getattr(self._settings, "clip_ring_seconds", 12.0),
                    width=getattr(self._settings, "clip_width", 640),
                )
            except Exception:
                logger.exception("clip recorder configuration failed for camera %s", camera.id)
        self._ensure_capture_worker(camera)
        logger.debug("camera added to engine: %s (%s)", camera.id, camera.name)

    def camera_updated(self, camera: Camera) -> None:
        """Re-ensure capture and apply new analysis config for a camera.

        Runtime resets (detector/tracker/stage state) mutate worker-owned
        fields, so they must not race an in-flight tick future: wait bounded
        for it first (a tick is normally <100 ms; a stuck detector must not
        block the API thread forever, hence the timeout — the next tick
        re-reads the new camera object anyway).
        """
        self._await_inflight(camera.id, timeout=2.0)
        with self._lock:
            rt = self._runtimes.get(camera.id)
            if rt is not None:
                rt.camera = camera
                rt.rules_loaded_at = 0.0  # re-read rules on next tick
                rt.detector = None
                rt.detector_key = None  # model may have changed -> rebuild
                if rt.tracker is not None:
                    rt.tracker.reset()
                rt.stage_runtime = StageRuntime()  # prune detectors/errors
                self._latest.pop(camera.id, None)
        if self._rule_engine is not None:
            try:
                self._rule_engine.reset_camera(camera.id)
            except Exception:
                logger.exception("rule engine reset failed for camera %s", camera.id)
        self._ensure_capture_worker(camera)

    def _await_inflight(self, camera_id: str, timeout: float) -> None:
        """Bounded wait for the camera's in-flight tick future (API thread)."""
        with self._lock:
            future = self._inflight.get(camera_id)
        if future is None:
            return
        try:
            future.result(timeout=timeout)
        except Exception:
            # Timeout or the tick's own failure — the reset below still runs on
            # best effort; a stuck worker keeps its old detector until the next
            # successful tick swaps it out via stages_for/_ensure_detector.
            pass

    def camera_removed(self, camera_id: str) -> None:
        """Drop all engine state for a camera."""
        with self._lock:
            self._runtimes.pop(camera_id, None)
            self._latest.pop(camera_id, None)
            for rule_id in [
                rid for rid, record in self._runtime_blocks.items() if record.get("camera_id") == camera_id
            ]:
                self._runtime_blocks.pop(rule_id, None)
        if self._clip_recorder is not None:
            try:
                self._clip_recorder.forget_camera(camera_id)
            except Exception:
                logger.exception("clip recorder cleanup failed for camera %s", camera_id)
        if self._capture is not None:
            try:
                self._capture.remove(camera_id)
            except Exception:
                logger.exception("capture removal failed for camera %s", camera_id)
        if self._rule_engine is not None:
            try:
                self._rule_engine.reset_camera(camera_id)
            except Exception:
                logger.exception("rule engine reset failed for camera %s", camera_id)
        logger.debug("camera removed from engine: %s", camera_id)

    def rule_changed(self, camera_id: str | None) -> None:
        """Invalidate cached rules (all cameras when ``camera_id`` is None)."""
        with self._lock:
            for cid, rt in self._runtimes.items():
                if camera_id is None or cid == camera_id:
                    rt.rules_loaded_at = 0.0

    # -- post-tick hooks (ReID collector contract) --------------------------------

    def register_post_tick(self, callback: Callable[[str, np.ndarray, list[Track], float], None]) -> None:
        """Register a hook invoked after every successful camera tick.

        Contract: ``callback(camera_id, frame_bgr, tracks, ts)`` runs on the
        analysis worker thread, after the rule tick (rules can never block or
        be delayed by hooks). Exceptions are logged (WARNING, throttled to one
        per callback per 60 s) and swallowed. Duplicate registrations are
        no-ops.

        Hooks only fire on ticks with fresh frames, so a camera outage simply
        starves subscribers (e.g. the ReID collector) and they resume when
        frames return. This hook serves ReID and any future frame consumers.
        """
        with self._post_tick_lock:
            if callback not in self._post_ticks:
                self._post_ticks.append(callback)

    def unregister_post_tick(self, callback: Callable) -> None:
        """Remove a previously registered hook; unknown callbacks are ignored."""
        with self._post_tick_lock:
            try:
                self._post_ticks.remove(callback)
            except ValueError:
                pass
            self._post_tick_warned_at.pop(id(callback), None)

    def clear_post_ticks(self) -> None:
        """Drop every registered hook (used by ``close``/``stop``)."""
        with self._post_tick_lock:
            self._post_ticks.clear()
            self._post_tick_warned_at.clear()

    def _run_post_ticks(self, camera_id: str, frame_bgr: np.ndarray, tracks: list[Track], ts: float) -> None:
        """Invoke hooks on the worker thread; guard + throttle everything."""
        with self._post_tick_lock:
            hooks = list(self._post_ticks)
        now = time.monotonic()
        for hook in hooks:
            try:
                hook(camera_id, frame_bgr, tracks, ts)
            except Exception as exc:
                key = id(hook)
                last = self._post_tick_warned_at.get(key, 0.0)
                if now - last >= POST_TICK_WARN_INTERVAL:
                    self._post_tick_warned_at[key] = now
                    logger.warning(
                        "post-tick hook %s.%s failed for camera %s: %s (suppressing repeats for %ss)",
                        type(hook).__module__,
                        getattr(hook, "__qualname__", "?"),
                        camera_id,
                        exc,
                        POST_TICK_WARN_INTERVAL,
                    )

    # -- API accessors ----------------------------------------------------------

    @property
    def clip_recorder(self) -> ClipRecorder:
        """The engine-owned ClipRecorder (shared with the API via AppState)."""
        return self._clip_recorder

    def latest_detections(self, camera_id: str) -> DetectionFrame | None:
        """Latest DetectionFrame produced for ``camera_id`` (or None)."""
        with self._lock:
            return self._latest.get(camera_id)

    def detector_names(self) -> dict[int, str]:
        """Class names of the loaded detector ({} before first load)."""
        with self._lock:
            for rt in self._runtimes.values():
                if rt.detector is not None:
                    return dict(rt.detector.names)
        return {}

    def stats(self) -> dict:
        """Engine snapshot for the system API and WebSocket stats."""
        cameras: dict[str, dict] = {}
        with self._lock:
            runtimes = list(self._runtimes.items())
        for cid, rt in runtimes:
            camera = self._registry.get(cid)
            cap = self._capture_stats(cid)
            cameras[cid] = {
                "fps_inference": round(rt.fps_inference, 2),
                "fps_capture": round(float(cap.get("fps_capture", 0.0) or 0.0), 2),
                "state": camera.status.state if camera is not None else "offline",
                "last_frame_at": rt.annotated_ts,
            }
        model_names = self.detector_names()
        return {
            "device": self._device_resolved,
            "device_requested": self._device_requested,
            "device_name": device_display_name(self._device_resolved),
            "model": {
                # ``name`` stays the SERVER DEFAULT model; per-camera models
                # in actual use are reported separately via ``models_in_use``.
                "name": getattr(self._settings, "model", None),
                "loaded": bool(model_names),
                "classes": sorted(model_names.values()) if model_names else [],
            },
            "models_in_use": self._models_in_use(),
            "cameras": cameras,
            "threads": threading.active_count(),
        }

    def _models_in_use(self) -> dict[str, int]:
        """Count analyzed cameras by their effective detector model.

        A camera's effective model is ``analysis.model`` or, when unset, the
        server default (``settings.model``). Only cameras the scheduler
        actually analyzes (enabled + ``always_on``) are counted.
        """
        default_model = getattr(self._settings, "model", None)
        counts: dict[str, int] = {}
        with self._lock:
            cameras = [rt.camera for rt in self._runtimes.values()]
        for camera in cameras:
            if not getattr(camera, "enabled", False):
                continue
            if getattr(getattr(camera, "analysis", None), "mode", "") != "always_on":
                continue
            name = getattr(getattr(camera, "analysis", None), "model", None) or default_model or "unknown"
            counts[name] = counts.get(name, 0) + 1
        return dict(sorted(counts.items()))

    def _capture_stats(self, camera_id: str) -> dict:
        """Per-camera CaptureManager stats ({} when unavailable).

        Contract: ``CaptureManager.stats(camera_id) -> {"state", "detail",
        "fps_capture", "last_frame_at", "seq"}``.
        """
        if self._capture is None:
            return {}
        try:
            stats = self._capture.stats(camera_id)
        except Exception:
            return {}
        return stats if isinstance(stats, dict) else {}

    def _raw_client_count(self, camera_id: str) -> int:
        """Attached raw MJPEG clients for ``camera_id`` (0 when unknown).

        Tolerates stream hubs without ``raw_clients`` (older fakes/implementations).
        """
        if self._stream_hub is None:
            return 0
        getter = getattr(self._stream_hub, "raw_clients", None)
        if not callable(getter):
            return 0
        try:
            return max(0, int(getter(camera_id) or 0))
        except Exception:
            return 0

    # -- scheduler ---------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            now = time.time()
            with self._lock:
                items = list(self._runtimes.items())
            for cid, rt in items:
                camera = self._registry.get(cid)
                if camera is None:
                    self.camera_removed(cid)
                    continue
                rt.camera = camera
                if not camera.enabled or camera.analysis.mode != "always_on":
                    continue
                if now < rt.next_due:
                    continue
                # Per-camera serialization: skip while the camera's previous
                # tick future is still running (latest-frame semantics keep
                # the next tick fresh; the due time is not advanced so the
                # camera catches up immediately after, matching the old
                # single-thread catch-up behavior).
                inflight = self._inflight.get(cid)
                if inflight is not None and not inflight.done():
                    continue
                period = 1.0 / min(max(camera.analysis.target_fps, 0.1), max(self._settings.analysis_max_fps, 0.1))
                rt.next_due = now + period
                self._submit_tick(camera, rt)
            self._stop.wait(SCHEDULER_POLL_SECONDS)

    def _submit_tick(self, camera: Camera, rt: _CameraRuntime) -> None:
        """Run one tick on the analysis worker pool (inline when no pool)."""
        if self._pool is None:
            try:
                self._tick(camera, rt)
            except Exception:
                logger.exception("analysis tick failed for camera %s (%s)", camera.id, camera.name)
            return
        try:
            future = self._pool.submit(self._tick, camera, rt)
        except RuntimeError:  # pool shut down while stopping
            return
        with self._lock:
            self._inflight[camera.id] = future
        future.add_done_callback(lambda fut, cid=camera.id: self._tick_done(cid, fut))

    def _tick_done(self, camera_id: str, future: Future) -> None:
        """Completion callback (worker thread): clear inflight, log failures."""
        with self._lock:
            if self._inflight.get(camera_id) is future:
                self._inflight.pop(camera_id, None)
        exc = future.exception()
        if exc is not None:
            logger.error("analysis tick failed for camera %s: %s", camera_id, exc)

    def _ensure_capture_worker(self, camera: Camera) -> None:
        if self._capture is None:
            return
        try:
            if camera.enabled and camera.analysis.mode == "always_on":
                try:
                    self._capture.ensure(camera)
                except TypeError:
                    self._capture.ensure(camera, self._settings)
            else:
                self._capture.remove(camera.id)
        except Exception:
            logger.exception("capture worker management failed for camera %s", camera.id)

    def _ensure_detector(self, camera: Camera, rt: _CameraRuntime):
        key = (camera.analysis.model or self._settings.model, self._device_resolved, int(self._settings.image_size))
        if rt.detector is not None and rt.detector_key == key:
            return rt.detector
        detector = build_detector(self._settings, camera, self._device_resolved)
        rt.detector = detector
        rt.detector_key = key
        # Rebuild (not reset) the tracker: a reset keeps the OLD model's class
        # names, so labels would be wrong after a model switch.
        rt.tracker = build_tracker("bytetrack", names=dict(detector.names), frame_rate=camera.analysis.target_fps)
        logger.info("detector ready for camera %s: %s", camera.id, key[0])
        return detector

    def _tick(self, camera: Camera, rt: _CameraRuntime) -> None:
        cid = camera.id
        if self._capture is None:
            return
        try:
            slot = self._capture.slot(cid)
        except Exception:
            logger.exception("capture slot lookup failed for camera %s", cid)
            return
        frame = slot.get() if slot is not None else None
        now = time.time()
        if frame is None or (now - frame.ts) > FRAME_STALE_SECONDS:
            self._set_camera_status(rt, camera, "offline", "no frames")
            # No fresh frames (outage): still drive the RULES so health
            # families (camera_offline) can fire/clear — detection rules see
            # zero tracks, which matches a dead feed. Throttled to 1/s.
            if now - rt.last_health_ts >= HEALTH_TICK_MIN_INTERVAL:
                rt.last_health_ts = now
                self._run_health_tick(camera, rt, now)
            return
        if frame.seq == rt.last_seq:
            return  # capture has not produced a new frame yet
        rt.last_seq = frame.seq

        # 1) Detection + tracking -------------------------------------------
        try:
            detector = self._ensure_detector(camera, rt)
        except DetectorLoadError as exc:
            logger.error("detector load failed for camera %s: %s", cid, exc)
            self._set_camera_status(rt, camera, "error", f"detector: {exc}")
            return
        try:
            if self._forward_lock is not None:
                with self._forward_lock:
                    detections = detector.detect(frame, camera.analysis.confidence, camera.analysis.classes)
            else:
                detections = detector.detect(frame, camera.analysis.confidence, camera.analysis.classes)
        except DetectionError as exc:
            # Every requested class unknown to this model: camera error, not a
            # silent all-classes fallback. detect() warns once
            # per label set itself; keep the per-tick log quiet here.
            self._set_camera_status(rt, camera, "error", f"detector: {exc}")
            return
        except Exception as exc:
            logger.warning("detector error for camera %s: %s", cid, exc)
            self._set_camera_status(rt, camera, "error", f"detector: {exc}")
            return
        try:
            tracks = rt.tracker.update(detections, frame.ts, frame.width, frame.height)
        except Exception:
            logger.exception("tracker error for camera %s", cid)
            tracks = []

        # 1b) Multi-stage inference (labels attach to tracks) ------------------
        try:
            self._stages.run_stages(camera, rt.stage_runtime, frame, tracks)
        except StageConfigError as exc:
            logger.error("invalid stage config for camera %s: %s", cid, exc)
            self._set_camera_status(rt, camera, "error", f"stages: {exc}")
            rt.stage_runtime.stages = ()
        else:
            stage_error = self._stages.stage_error(rt.stage_runtime)
            if stage_error:
                self._set_camera_status(rt, camera, "error", f"detector: {stage_error}")

        # Measured inference fps (EMA over wall-clock tick deltas).
        if rt.last_tick_wall is not None:
            dt = now - rt.last_tick_wall
            if dt > 1e-3:
                inst = 1.0 / dt
                rt.fps_inference = inst if rt.fps_inference <= 0 else 0.7 * rt.fps_inference + 0.3 * inst
        rt.last_tick_wall = now

        dframe = DetectionFrame(
            camera_id=cid,
            seq=frame.seq,
            ts=frame.ts,
            width=frame.width,
            height=frame.height,
            fps=round(rt.fps_inference, 2),
            detections=detections,
            tracks=tracks,
        )
        with self._lock:
            self._latest[cid] = dframe

        # 2) Rules -----------------------------------------------------------
        rules = self._camera_rules(rt, cid)
        outcome = None
        if self._rule_engine is not None and rules is not None:
            try:
                camera_online = True if self._capture is None else bool(self._capture.alive(cid))
                outcome = self._rule_engine.tick(camera, rules, tracks, now, camera_online=camera_online)
            except Exception:
                logger.exception("rule engine tick failed for camera %s", cid)
                outcome = None

        # 2b) Post-tick hooks (ReID contract): on this worker thread, after
        # the rule tick so rule evaluation can never block hooks. Zero-cost
        # guard when no hooks are registered.
        if self._post_ticks:
            self._run_post_ticks(cid, frame.data, tracks, frame.ts)

        # 3) Annotation + streaming ------------------------------------------
        zones = []
        for rule in rules or []:
            if getattr(rule, "enabled", True):
                zones.extend(getattr(rule, "zones", []) or [])
        alarm = self._alarm_active(rt, now)
        self._update_trails(rt, tracks)

        annotated = None
        raw_jpeg = None
        encode_started = time.perf_counter()
        try:
            annotated = self._annotator.annotate(
                frame.data,
                dframe,
                zones,
                alarm=alarm,
                extra={"trails": rt.trails, "osd_text": f"{camera.name}  {iso()}"},
            )
            annotated_jpeg = self._annotator.encode_jpeg(annotated, camera.stream.jpeg_quality)
            # The annotated JPEG is the product's core (live wall + event
            # evidence) and encodes every tick; the raw JPEG is only needed
            # for raw MJPEG clients and the raw snapshot, so throttle it when
            # nobody is watching raw.
            raw_jpeg = None
            if raw_encode_due(self._raw_client_count(cid), rt.last_raw_encode_ts, now):
                raw_jpeg = self._annotator.encode_jpeg(frame.data, camera.stream.jpeg_quality)
                rt.last_raw_encode_ts = now
            rt.annotated_jpeg = annotated_jpeg
            rt.annotated_ts = frame.ts
            encode_ms = (time.perf_counter() - encode_started) * 1000.0
            rt.encode_ms_ema = encode_ms if rt.encode_ms_ema <= 0 else (
                TIMING_EMA_ALPHA * encode_ms + (1.0 - TIMING_EMA_ALPHA) * rt.encode_ms_ema
            )
            if self._stream_hub is not None:
                try:
                    self._stream_hub.update_jpeg(cid, annotated_jpeg, frame.ts)
                    if raw_jpeg is not None:
                        self._stream_hub.update_raw(cid, raw_jpeg, frame.ts)
                except Exception:
                    logger.exception("stream hub update failed for camera %s", cid)
        except Exception:
            logger.exception("annotation failed for camera %s", cid)
            annotated_jpeg = b""

        # Stream rate: the annotated push cadence equals the tick cadence when
        # encoding succeeds (EMA-smoothed by fps_inference itself).
        if rt.annotated_jpeg:
            rt.fps_stream = rt.fps_inference

        # 3b) Clip ring buffer (cheap; a failure here must never stall ticks) --
        if self._clip_recorder is not None:
            try:
                # Prefer the raw JPEG when the throttle produced one; otherwise
                # hand over the raw BGR frame and let the recorder encode it.
                self._clip_recorder.record(cid, frame.ts, raw_jpeg if raw_jpeg is not None else frame.data)
            except Exception:
                logger.exception("clip ring record failed for camera %s", cid)

        # 4) Event outcomes (needs the freshly annotated JPEG for evidence) ---
        if outcome is not None:
            self._process_outcome(camera, rt, outcome, annotated_jpeg)

        # 5) Throttled detections message -------------------------------------
        if now - rt.last_msg_ts >= DETECTIONS_MSG_MIN_INTERVAL:
            rt.last_msg_ts = now
            self._bus.publish_threadsafe(detections_payload(dframe, tracks))

        # 6) Throttled stream.stats (≤1/s per camera) --------------------------------
        if now - rt.last_stats_ts >= STREAM_STATS_MIN_INTERVAL:
            rt.last_stats_ts = now
            self._publish_stream_stats(rt, cid)

        self._set_camera_status(
            rt,
            camera,
            None,
            None,
            fps_inference=rt.fps_inference,
            fps_capture=self._capture_fps(cid),
            last_frame_at=frame.ts,
        )

    def _publish_stream_stats(self, rt: _CameraRuntime, cid: str) -> None:
        """Publish per-camera throughput stats (throttled by the caller)."""
        self._bus.publish_threadsafe(
            {
                "type": "stream.stats",
                "camera_id": cid,
                "ts": now_unix(),
                "stats": {
                    "fps_capture": round(self._capture_fps(cid), 2),
                    "fps_inference": round(rt.fps_inference, 2),
                    "fps_stream": round(rt.fps_stream, 2),
                    "encode_ms_ema": round(rt.encode_ms_ema, 2),
                    "workers": max(1, min(8, int(getattr(self._settings, "analysis_workers", 1) or 1))),
                },
            }
        )

    def _run_health_tick(self, camera: Camera, rt: _CameraRuntime, now: float) -> None:
        """Drive the rule engine with zero tracks during a no-frame period.

        The historical pipeline only evaluated rules while fresh frames
        flowed, so ``camera_offline`` health rules never fired during a real
        outage. This tick feeds the engine ``tracks=[]`` and the capture
        manager's liveness so offline timers start and clear; raised/ended
        outcomes reuse the last annotated JPEG as evidence (health events
        carry no snapshot requirement). Skipped entirely without a rule
        engine or configured rules (cheap no-op when healthy).
        """
        if self._rule_engine is None:
            return
        rules = self._camera_rules(rt, camera.id)
        if not rules:
            return
        camera_online = True if self._capture is None else bool(self._capture.alive(camera.id))
        try:
            outcome = self._rule_engine.tick(camera, rules, [], now, camera_online=camera_online)
        except Exception:
            logger.exception("health rule tick failed for camera %s", camera.id)
            return
        if outcome is not None and (getattr(outcome, "raised", None) or getattr(outcome, "ended", None) or getattr(outcome, "contributors", None)):
            self._process_outcome(camera, rt, outcome, rt.annotated_jpeg)

    # -- helpers -----------------------------------------------------------------

    def _camera_rules(self, rt: _CameraRuntime, cid: str) -> list:
        now = time.time()
        if now - rt.rules_loaded_at >= RULES_REFRESH_SECONDS:
            try:
                rt.rules = self._rule_store.list_for_camera(cid)
                rt.rules_loaded_at = now
            except Exception:
                logger.exception("rule listing failed for camera %s", cid)
                rt.rules = []
                rt.rules_loaded_at = now
        return rt.rules

    def _alarm_active(self, rt: _CameraRuntime, now: float) -> bool:
        while rt.alarms and now - rt.alarms[0] > ALARM_MEMORY_SECONDS:
            rt.alarms.popleft()
        return bool(rt.alarms)

    def _update_trails(self, rt: _CameraRuntime, tracks) -> None:
        live = set()
        for track in tracks:
            live.add(track.track_id)
            pts = rt.trails.setdefault(track.track_id, deque(maxlen=TRAIL_MAX_POINTS))
            x1, _, x2, y2 = track.bbox
            pts.append(((x1 + x2) / 2.0, y2))
        for tid in [tid for tid in rt.trails if tid not in live]:
            rt.trails.pop(tid, None)

    def _set_camera_status(self, rt: _CameraRuntime, camera: Camera, state: str | None, detail: str | None, **extra) -> None:
        """Push a status transition (deduplicated) or silent stats refresh."""
        if state is not None:
            detail = detail or ""
            if rt.last_status_state == state and rt.last_status_detail == detail:
                state = None  # already reported; fall through to stats only
            else:
                rt.last_status_state = state
                rt.last_status_detail = detail
        try:
            if hasattr(self._registry, "set_status_stats"):
                payload = {
                    "fps_capture": extra.get("fps_capture"),
                    "fps_inference": extra.get("fps_inference"),
                    "last_frame_at": extra.get("last_frame_at"),
                }
                payload = {k: v for k, v in payload.items() if v is not None}
                if payload:
                    self._registry.set_status_stats(camera.id, **payload)
        except Exception as exc:
            logger.debug("set_status_stats unsupported for %s: %s", camera.id, exc)
        if state is not None:
            try:
                self._registry.set_status(camera.id, state, detail or "")
                payload = self._public_camera(camera)
                if payload is not None:
                    self._bus.publish_threadsafe({"type": "camera.status", "camera": payload})
            except Exception:
                logger.exception("status update failed for camera %s", camera.id)

    def _process_outcome(self, camera: Camera, rt: _CameraRuntime, outcome, annotated_jpeg: bytes) -> None:
        raised = list(getattr(outcome, "raised", []) or [])
        ended = list(getattr(outcome, "ended", []) or [])
        contributors = list(getattr(outcome, "contributors", []) or [])
        escalated = list(getattr(outcome, "escalated", []) or [])
        blocked = list(getattr(outcome, "runtime_blocked", []) or [])
        for event in raised:
            try:
                self._handle_raised(camera, rt, event, annotated_jpeg)
            except Exception:
                logger.exception("event handling failed for camera %s", camera.id)
        for ended_item in ended:
            try:
                # EngineOutcome.ended carries (event_id, ended_at) tuples.
                if isinstance(ended_item, (tuple, list)) and len(ended_item) >= 2:
                    event_id, ended_at = str(ended_item[0]), float(ended_item[1])
                else:
                    event_id, ended_at = str(ended_item), now_unix()
                updated = self._event_store.end(event_id, ended_at)
                event = updated or self._event_store.get(event_id)
                if event is not None:
                    # Rule resolve_mode="auto": the condition ending IS the
                    # resolution — the event must not linger open until a
                    # human acks it (event lifecycle).
                    if self._should_auto_resolve(rt, event):
                        resolved = self._event_store.resolve(event_id, ended_at)
                        if resolved is not None:
                            event = resolved
                    self._bus.publish_threadsafe({"type": "event.updated", "event": event.to_api()})
            except Exception:
                logger.exception("event end failed (%s)", ended_item)
        for contribution in contributors:
            try:
                self._handle_contributor(contribution)
            except Exception:
                logger.exception("contributor merge failed (%s)", contribution)
        for upgrade in escalated:
            try:
                self._handle_escalation(upgrade)
            except Exception:
                logger.exception("escalation handling failed (%s)", upgrade)
        for entry in blocked:
            try:
                self._record_runtime_block(entry)
            except Exception:
                logger.exception("runtime-block recording failed (%s)", entry)

    def _should_auto_resolve(self, rt: _CameraRuntime, event) -> bool:
        """True when the event's rule has ``resolve_mode="auto"``.

        Unknown rules (deleted between raise and end) default to manual —
        resolving events of rules nobody can inspect is the unsafe direction.
        """
        rule_store_rules = getattr(rt, "rules", None)
        if not rule_store_rules:
            return False
        rule_id = getattr(event, "rule_id", None)
        for rule in rule_store_rules:
            if getattr(rule, "id", None) == rule_id:
                return str(getattr(rule, "resolve_mode", "manual")) == "auto"
        return False

    def _handle_escalation(self, upgrade: dict) -> None:
        """Apply one escalation-ladder upgrade to its persisted event.

        The engine already picked the winning rung and mutated its cached
        event; here we persist ``severity`` + ``payload["escalated_to"]`` and
        publish ``event.updated`` so WS clients refresh their banners.
        """
        event_id = str(upgrade.get("event_id") or "")
        severity = str(upgrade.get("severity") or "")
        if not event_id or not severity:
            return
        event = self._event_store.get(event_id)
        if event is None:
            return
        event.severity = severity  # type: ignore[assignment]
        event.payload["escalated_to"] = severity
        # Targeted update: a full-row write from this worker snapshot could
        # resurrect stale lifecycle state over a concurrent API ack/close.
        self._event_store.update_fields(event.id, {"severity": severity, "payload": event.payload})
        self._bus.publish_threadsafe({"type": "event.updated", "event": event.to_api()})
        logger.info(
            "event %s escalated to %s (rule %s, camera %s)",
            event_id,
            severity,
            upgrade.get("rule_id"),
            upgrade.get("camera_id"),
        )

    def _record_runtime_block(self, entry: dict) -> None:
        """Keep the latest ``runtime_blocked`` record per rule id (bounded)."""
        rule_id = str(entry.get("rule_id") or "")
        if not rule_id:
            return
        record = {key: entry[key] for key in ("camera_id", "rule_id", "type", "reason") if key in entry}
        try:
            record["ts"] = float(entry.get("ts") or now_unix())
        except (TypeError, ValueError):
            record["ts"] = now_unix()
        with self._lock:
            self._runtime_blocks[rule_id] = record
            while len(self._runtime_blocks) > RUNTIME_BLOCKS_MAX:
                self._runtime_blocks.pop(next(iter(self._runtime_blocks)))

    @property
    def runtime_blocks(self) -> dict[str, dict]:
        """Latest ``runtime_blocked`` record per rule id (surfaced by ``GET /rules``)."""
        with self._lock:
            return {rule_id: dict(record) for rule_id, record in self._runtime_blocks.items()}

    def _handle_raised(self, camera: Camera, rt: _CameraRuntime, event, annotated_jpeg: bytes) -> None:
        if bool(getattr(event, "dry_run", False)):
            logger.debug("dry-run event from rule %s not persisted", event.rule_id)
            return
        jpeg = annotated_jpeg or rt.annotated_jpeg
        if jpeg:
            snapshot_path = self._write_evidence(event.id, jpeg)
            if snapshot_path:
                event.snapshot_path = snapshot_path
        self._event_store.create(event)
        rt.alarms.append(now_unix())
        self._bus.publish_threadsafe({"type": "event.created", "event": event.to_api()})
        logger.info(
            "event %s (%s/%s) raised on camera %s by rule %s",
            event.id,
            event.type,
            event.severity,
            camera.id,
            event.rule_id,
        )
        self._dispatch_actions(camera, rt, event)
        self._schedule_clip(camera, rt, event)

    def _schedule_clip(self, camera: Camera, rt: _CameraRuntime, event) -> None:
        """Submit post-event clip assembly on the action executor (never blocks ticks)."""
        recorder = self._clip_recorder
        if recorder is None or self._executor is None:
            return
        rule = next((r for r in rt.rules if getattr(r, "id", "") == event.rule_id), None)
        params = (getattr(rule, "params", None) or {}) if rule is not None else {}
        if params.get("clip") is False:
            return  # clips explicitly disabled for this rule (default is ON)
        try:
            post = float(params.get("clip_post_seconds", self._settings.clip_post_seconds))
        except (TypeError, ValueError):
            post = float(self._settings.clip_post_seconds)
        post = max(0.0, min(post, MAX_CLIP_POST_SECONDS))
        try:
            recorder.schedule(event, camera, rule, self._executor, post_seconds=post)
        except Exception:
            logger.exception("clip scheduling failed for event %s", event.id)

    def _write_evidence(self, event_id: str, jpeg: bytes) -> str | None:
        try:
            evidence_dir = Path(self._settings.evidence_dir)
            evidence_dir.mkdir(parents=True, exist_ok=True)
            final = evidence_dir / f"{event_id}.jpg"
            tmp = evidence_dir / f".{event_id}.jpg.tmp"
            tmp.write_bytes(jpeg)
            os.replace(tmp, final)
            return f"snapshots/evidence/{event_id}.jpg"
        except Exception:
            logger.exception("evidence write failed for event %s", event_id)
            return None

    def _dispatch_actions(self, camera: Camera, rt: _CameraRuntime, event) -> None:
        if self._action_runner is None or self._executor is None:
            return
        rule = next((r for r in rt.rules if getattr(r, "id", "") == event.rule_id), None)
        if rule is None:
            return
        if not any(getattr(a, "type", "banner") != "banner" for a in rule.actions):
            return  # banner-only rules are handled by the UI
        self._executor.submit(self._run_actions, event, camera, rule)

    def _run_actions(self, event, camera: Camera, rule) -> None:
        try:
            self._action_runner.execute(event, camera, rule, self._annotated_frame_provider())
        except Exception:
            logger.exception("action dispatch failed for event %s", event.id)
        finally:
            # The snapshot action attaches ``event.snapshot_path`` in place on
            # its own copy — persist it, or the evidence file exists on disk
            # while GET /events/{id}/snapshot.jpg 404s.
            try:
                fresh = self._event_store.get(event.id)
                if fresh is not None and event.snapshot_path and not fresh.snapshot_path:
                    self._event_store.update_fields(event.id, {"snapshot_path": event.snapshot_path})
            except Exception:
                logger.exception("snapshot path persist failed for event %s", event.id)

    def _annotated_frame_provider(self):
        def provide(camera_id: str) -> bytes | None:
            rt = self._runtimes.get(camera_id)
            if rt is None or not rt.annotated_jpeg:
                return None
            return rt.annotated_jpeg

        return provide

    def _handle_contributor(self, contribution: dict) -> None:
        event_id = contribution.get("event_id")
        track_ids = contribution.get("track_ids") or []
        if not event_id:
            return
        event = self._event_store.get(event_id)
        if event is None:
            return
        merged = sorted(set(event.track_ids) | {int(t) for t in track_ids})
        if merged == event.track_ids:
            return
        event.track_ids = merged
        # Targeted update (see _handle_escalation — no full-row rewrite).
        self._event_store.update_fields(event.id, {"track_ids": merged})
        self._bus.publish_threadsafe({"type": "event.updated", "event": event.to_api()})
