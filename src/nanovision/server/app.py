"""FastAPI application factory: lifespan wiring, middleware, error handling.

Domain modules (registry, stores, bus, engine, action runner) are imported
lazily inside the lifespan so ``import nanovision.server.app`` stays clean even
when the vision stack is not installed; the server then boots in a degraded
mode where affected endpoints answer with 503 envelopes.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from importlib import import_module
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from nanovision import __version__
from nanovision.config import Settings, load_settings
from nanovision.db import Database
from nanovision.logging import setup_logging

from . import (
    api_cameras,
    api_events,
    api_onvif,
    api_rules,
    api_storage,
    api_stream_ws,
    api_system,
    storage_ops,
    ws,
)
from .deps import AppState
from .static import mount_static
from .streaming import StreamHub

log = logging.getLogger(__name__)

_STATUS_CODE_MAP = {
    400: "validation_failed",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "method_not_allowed",
    409: "conflict",
    502: "upstream_error",
    501: "unsupported_capability",
    503: "dependency_unavailable",
}


def _error_response(
    status_code: int, code: str, message: str, details: dict[str, Any] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"error": {"code": code, "message": str(message), "details": details or {}}},
    )


# ---------------------------------------------------------------------------
# Lifespan: build AppState and start the engine
# ---------------------------------------------------------------------------


def _import_optional(module_name: str, attr: str) -> Callable[..., Any] | None:
    """Import a domain class if present; warn (not fail) when missing."""
    try:
        module = import_module(module_name)
    except ImportError as exc:
        log.warning("optional module %s is unavailable: %s", module_name, exc)
        return None
    obj = getattr(module, attr, None)
    if obj is None:
        log.warning("optional module %s has no %s", module_name, attr)
    return obj


def _build_action_runner(settings: Settings) -> Any:
    cls = _import_optional("nanovision.events.actions", "ActionRunner")
    if cls is None:
        return None
    try:
        return cls(settings)
    except TypeError:
        # SPEC signature carries an annotator provider second.
        return cls(settings, None)


def _build_engine(
    settings: Settings,
    registry,
    rule_store,
    event_store,
    bus,
    stream_hub,
    action_runner,
    metric_sink=None,
) -> Any:
    cls = _import_optional("nanovision.inference.pipeline", "AnalysisEngine")
    if cls is None:
        return None
    try:
        return cls(
            settings,
            registry,
            rule_store,
            event_store,
            bus,
            stream_hub,
            action_runner,
            metric_sink=metric_sink,
        )
    except TypeError:
        # Legacy engine builds without the metric_sink keyword.
        try:
            return cls(settings, registry, rule_store, event_store, bus, stream_hub, action_runner)
        except TypeError:
            return cls(settings, registry, rule_store, event_store, bus, stream_hub)


def _build_metrics(settings: Settings, db, bus) -> tuple[Any, Any]:
    """Metrics store + WS sink; degraded to (None, None) when unavailable."""
    store_cls = _import_optional("nanovision.metrics.store", "MetricsStore")
    sink_cls = _import_optional("nanovision.metrics.sink", "MetricSink")
    if store_cls is None or sink_cls is None:
        return None, None
    try:
        store = store_cls(db)
        sink = sink_cls(store, bus=bus)
    except Exception:
        log.exception("metrics subsystem could not be built; /metrics degrades")
        return None, None
    return store, sink


def _build_reid_collector(settings: Settings, db, engine) -> Any:
    """ReID track collector hooked into the engine; None when unavailable/disabled."""
    if engine is None or not hasattr(engine, "register_post_tick"):
        return None
    if str(getattr(settings, "reid_enabled", "auto")).lower() == "0":
        return None
    build_embedder = _import_optional("nanovision.reid.embedder", "build_embedder")
    store_cls = _import_optional("nanovision.reid.store", "ReidStore")
    collector_cls = _import_optional("nanovision.reid.collector", "ReIDCollector")
    if build_embedder is None or store_cls is None or collector_cls is None:
        return None
    try:
        embedder, reason = build_embedder(settings)
        if embedder is None:
            log.info("reid collector disabled: %s", reason)
            return None
        store = store_cls(db, settings)
        collector = collector_cls(store, embedder, settings)
        collector.register(engine)
        return collector
    except Exception:
        log.exception("reid collector could not be started; disabled for this run")
        return None


def _build_clip_recorder(settings: Settings, engine) -> Any:
    """Prefer the engine-owned ClipRecorder so job status reflects real work."""
    recorder = getattr(engine, "clip_recorder", None)
    if recorder is not None:
        return recorder
    cls = _import_optional("nanovision.media.clips", "ClipRecorder")
    if cls is None:
        return None
    try:
        return cls(settings)
    except Exception:
        log.exception("clip recorder could not be built; clip endpoints degrade")
        return None


def _resolve_device(settings: Settings, engine) -> tuple[str, str, str]:
    """Return (requested, resolved, human name) without hard torch dependency."""
    requested = settings.device
    resolved = requested
    if engine is not None and hasattr(engine, "stats"):
        try:
            stats = engine.stats() or {}
        except Exception:
            stats = {}
        for key in ("device_resolved", "resolved_device", "device"):
            value = stats.get(key)
            if isinstance(value, str) and value:
                resolved = value
                break
            if isinstance(value, dict):
                resolved = str(value.get("resolved") or value.get("name") or requested)
                break
    if resolved in ("", "auto", "unknown"):
        try:
            from nanovision.inference.device import resolve_torch_device  # lazy import

            req, res = resolve_torch_device(settings)
            if req:
                requested = req
            resolved = res
        except Exception as exc:
            log.info("device auto-resolution unavailable (%s); assuming cpu", exc)
            resolved = "cpu" if requested == "auto" else requested
    return requested, resolved, _device_label(resolved)


def _device_label(resolved: str) -> str:
    value = (resolved or "").lower()
    if value.startswith("cuda"):
        return f"NVIDIA CUDA ({resolved})"
    if value.startswith("rocm"):
        return "AMD ROCm"
    if value == "mps":
        return "Apple MPS (Metal)"
    return "CPU"


def _model_info(settings: Settings, engine) -> dict[str, Any]:
    info: dict[str, Any] = {"name": settings.model, "loaded": False, "classes": []}
    if engine is None or not hasattr(engine, "stats"):
        return info
    try:
        stats = engine.stats() or {}
    except Exception:
        return info
    model_stats = stats.get("model")
    if isinstance(model_stats, dict):
        for key in ("name", "loaded", "classes"):
            if key in model_stats:
                info[key] = model_stats[key]
        return info
    if "model_loaded" in stats:
        info["loaded"] = bool(stats["model_loaded"])
    if isinstance(stats.get("classes"), list):
        info["classes"] = stats["classes"]
    return info
# ---------------------------------------------------------------------------
# Storage retention worker (runtime-rules driven)
# ---------------------------------------------------------------------------

_RETENTION_FIRST_RUN_DELAY = 60.0  # seconds after boot
_RETENTION_LOAD_RETRY_SECONDS = 60.0


def _run_storage_sweep(
    settings: Settings,
    state: AppState,
    rules: dict[str, Any] | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run one storage-rules sweep synchronously (called in a worker thread)."""
    if rules is None:
        rules = storage_ops.load_rules(state.db)
    return storage_ops.sweep(settings, state, rules=rules, dry_run=dry_run)


def _next_sweep_interval(rules: dict[str, Any]) -> float:
    """Sleep interval derived from the saved rules (seconds, >= 1)."""
    try:
        return max(1.0, float(rules.get("sweep_interval_seconds", 3600)))
    except (TypeError, ValueError):
        return 3600.0


async def _wait_or_wake(wake_event: asyncio.Event | None, timeout: float) -> None:
    """Wait up to ``timeout`` seconds, returning early when ``wake_event`` fires."""
    timeout = max(0.0, float(timeout))
    if wake_event is None:
        await asyncio.sleep(timeout)
        return
    try:
        await asyncio.wait_for(wake_event.wait(), timeout=timeout)
    except TimeoutError:
        return
    wake_event.clear()


async def _retention_worker(
    settings: Settings,
    state: AppState,
    *,
    first_run_delay: float = _RETENTION_FIRST_RUN_DELAY,
) -> None:
    """Runtime-rules-driven storage retention loop.

    Each cycle reloads ``storage_rules_v1`` from the database. When
    ``enabled`` is false the worker skips sweeping and waits for a rules
    change; otherwise it applies the rules (age purges + capacity caps via
    ``storage_ops.sweep``) in a worker thread, then sleeps for
    ``sweep_interval_seconds`` or until the API wakes it after ``PUT
    /storage/rules``. The first cycle starts ``first_run_delay`` seconds
    after boot (tests pass ``first_run_delay=0`` for determinism).
    """
    wake_event = getattr(state, "storage_wake_event", None)
    log.info(
        "storage retention worker started (first sweep in %ds)",
        int(max(0.0, first_run_delay)),
    )
    try:
        if first_run_delay > 0:
            await _wait_or_wake(wake_event, first_run_delay)
        while True:
            rules: dict[str, Any] | None
            try:
                rules = await asyncio.to_thread(storage_ops.load_rules, state.db)
            except Exception:
                log.exception("retention: could not load storage rules; retrying")
                rules = None
            if rules is None:
                await _wait_or_wake(wake_event, _RETENTION_LOAD_RETRY_SECONDS)
                continue
            if not rules.get("enabled", True):
                log.debug("retention: storage cleanup disabled; waiting for rule change")
                await _wait_or_wake(wake_event, _next_sweep_interval(rules))
                continue
            try:
                # SQLite deletes + filesystem walks must not block the event
                # loop while the server is answering HTTP/WS traffic.
                result = await asyncio.to_thread(_run_storage_sweep, settings, state, rules)
                deleted = result.get("deleted") or {}
                if any(int(v or 0) for v in deleted.values()):
                    log.info(
                        "retention sweep: %s; freed %d bytes",
                        ", ".join(f"{k}={v}" for k, v in deleted.items() if v),
                        int(result.get("freed_bytes") or 0),
                    )
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("retention sweep failed; worker continues")
            await _wait_or_wake(wake_event, _next_sweep_interval(rules))
    except asyncio.CancelledError:
        log.info("storage retention worker stopped")
        raise


async def _build_state(settings: Settings) -> AppState:
    """Construct every subsystem; missing optional modules degrade gracefully."""
    settings.ensure_dirs()
    setup_logging(settings.log_level, settings.logs_dir / "server.log")
    db = Database(settings.db_path)

    registry = None
    registry_cls = _import_optional("nanovision.cameras.registry", "CameraRegistry")
    if registry_cls is not None:
        registry = registry_cls(db, settings, settings.max_cameras)
        if hasattr(registry, "load"):
            try:
                registry.load()
            except Exception:
                log.exception("registry.load failed")

    rule_store = None
    rule_store_cls = _import_optional("nanovision.rules.store", "RuleStore")
    if rule_store_cls is not None:
        rule_store = rule_store_cls(db)

    event_store = None
    event_store_cls = _import_optional("nanovision.events.store", "EventStore")
    if event_store_cls is not None:
        event_store = event_store_cls(db)

    bus = None
    bus_cls = _import_optional("nanovision.events.bus", "EventBus")
    if bus_cls is not None:
        bus = bus_cls()
        set_loop = getattr(bus, "set_loop", None)
        if callable(set_loop):
            try:
                set_loop(asyncio.get_running_loop())
            except Exception:
                log.exception("bus.set_loop failed")

    stream_hub = StreamHub()
    action_runner = _build_action_runner(settings)
    metric_store, metric_sink = _build_metrics(settings, db, bus)
    engine = _build_engine(
        settings,
        registry,
        rule_store,
        event_store,
        bus,
        stream_hub,
        action_runner,
        metric_sink,
    )
    clip_recorder = _build_clip_recorder(settings, engine)
    reid_collector = _build_reid_collector(settings, db, engine)
    reid_store = getattr(reid_collector, "store", None)

    if engine is not None and hasattr(engine, "start"):
        try:
            engine.start()
            if registry is not None and hasattr(engine, "camera_added"):
                for camera in registry.list():
                    engine.camera_added(camera)
            log.info("analysis engine started")
        except Exception:
            log.exception("analysis engine failed to start")

    requested, resolved, name = _resolve_device(settings, engine)
    return AppState(
        settings=settings,
        db=db,
        registry=registry,
        rule_store=rule_store,
        event_store=event_store,
        bus=bus,
        stream_hub=stream_hub,
        engine=engine,
        action_runner=action_runner,
        clip_recorder=clip_recorder,
        metric_store=metric_store,
        metric_sink=metric_sink,
        reid_store=reid_store,
        reid_embedder=getattr(reid_collector, "embedder", None),
        reid_collector=reid_collector,
        started_at=time.time(),
        device_requested=requested,
        device_resolved=resolved,
        device_name=name,
        model_info=_model_info(settings, engine),
    )


async def _shutdown_state(state: AppState) -> None:
    """Stop the engine, close the bus, close the database.

    Ordering matters: everything that touches the database — capture/
    analysis ticks, clip finalization, metrics flush, registry persistence —
    must be FULLY stopped (not merely signalled) before ``db.close()``. The
    engine drains its in-flight tick futures inside ``stop()`` (see
    inference/pipeline.py) so no component can race the close below
    (previously an analysis tick could still be listing rules while the DB
    closed, logging "rule listing failed" and silently falling back to an
    empty rule set).
    """
    # Give pending clip assemblies (submitted on the engine executor) a short,
    # bounded window to finish writing before the engine shuts that executor
    # down and cancels whatever is still queued.
    recorder = getattr(state, "clip_recorder", None)
    if recorder is not None and hasattr(recorder, "close"):
        try:
            recorder.close()
        except Exception:
            log.exception("clip recorder close failed during shutdown")
    engine = state.engine
    if engine is not None and hasattr(engine, "stop"):
        try:
            engine.stop()
        except Exception:
            log.exception("engine.stop failed")
    collector = getattr(state, "reid_collector", None)
    if collector is not None and hasattr(collector, "close"):
        # Unhook from the (now stopped) engine; the store flushes on close below.
        try:
            collector.close()
        except Exception:
            log.exception("reid collector close failed during shutdown")
    reid_store = getattr(state, "reid_store", None)
    if reid_store is not None and hasattr(reid_store, "close"):
        try:
            reid_store.close()
        except Exception:
            log.exception("reid store close failed during shutdown")
    metric_sink = getattr(state, "metric_sink", None)
    if metric_sink is not None and hasattr(metric_sink, "close"):
        # Drains the queue and flushes buffered samples before the DB closes.
        try:
            metric_sink.close()
        except Exception:
            log.exception("metric sink close failed during shutdown")
    registry = state.registry
    if registry is not None and hasattr(registry, "flush_pending"):
        # The engine is stopped, so no more stats updates can arrive; write
        # any coalesced status rows before the database closes.
        try:
            registry.flush_pending()
        except Exception:
            log.exception("registry.flush_pending failed during shutdown")
    bus = state.bus
    if bus is not None:
        for method in ("close", "aclose", "stop"):
            fn = getattr(bus, method, None)
            if fn is None:
                continue
            try:
                result = fn()
                if inspect.isawaitable(result):
                    await result
            except Exception:
                log.exception("bus.%s failed during shutdown", method)
            break
    if state.db is not None:
        try:
            state.db.close()
        except Exception:
            pass
    log.info("NanoVision server stopped")


def _lifespan_factory(settings: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        state = await _build_state(settings)
        app.state.nanovision = state
        # Wake handle for PUT /storage/rules; attached dynamically so the
        # shared AppState dataclass keeps its existing fields.
        state.storage_wake_event = asyncio.Event()
        retention_task = asyncio.create_task(_retention_worker(settings, state))
        log.info(
            "NanoVision %s ready on %s:%s (device=%s, data_dir=%s)",
            __version__,
            settings.host,
            settings.port,
            state.device_resolved,
            settings.data_dir,
        )
        try:
            yield
        finally:
            retention_task.cancel()
            try:
                await retention_task
            except asyncio.CancelledError:
                pass
            await _shutdown_state(state)

    return lifespan


# ---------------------------------------------------------------------------
# Middleware + exception handlers
# ---------------------------------------------------------------------------


def _register_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(request: Request, call_next):
        request_id = uuid.uuid4().hex[:12]
        request.state.request_id = request_id
        started = time.monotonic()
        response = await call_next(request)
        duration_ms = (time.monotonic() - started) * 1000
        response.headers["X-Request-Id"] = request_id
        log.debug(
            "%s %s -> %s (%.1f ms) [%s]",
            request.method,
            request.url.path,
            response.status_code,
            duration_ms,
            request_id,
        )
        return response


def _register_exception_handlers(app: FastAPI) -> None:
    def value_error_handler(request: Request, exc: ValueError):
        return _error_response(400, "validation_failed", str(exc) or "invalid value")

    def key_error_handler(request: Request, exc: KeyError):
        message = str(exc.args[0]) if exc.args else "resource not found"
        return _error_response(404, "not_found", message.strip("'\""))

    def http_exception_handler(request: Request, exc: HTTPException):
        code = _STATUS_CODE_MAP.get(exc.status_code, "http_error")
        headers = getattr(exc, "headers", None)
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": code, "message": str(exc.detail), "details": {}}},
            headers=headers,
        )

    def validation_error_handler(request: Request, exc: RequestValidationError):
        errors = [
            {"type": e.get("type"), "loc": [str(p) for p in e.get("loc", [])], "msg": e.get("msg")}
            for e in exc.errors()
        ]
        return _error_response(
            400, "validation_failed", "request validation failed", details={"errors": errors}
        )

    def unhandled_error_handler(request: Request, exc: Exception):
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        # Detail goes to the log only — exception text can disclose internals
        # (paths, SQL) to API callers. Request-id in the response
        # lets the operator correlate.
        return _error_response(500, "internal_error", "unexpected server error")

    app.add_exception_handler(ValueError, value_error_handler)
    app.add_exception_handler(KeyError, key_error_handler)
    app.add_exception_handler(HTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(Exception, unhandled_error_handler)

    # Revision conflicts come from the camera registry and the rules store.
    def revision_conflict_handler(request: Request, exc: Exception):
        return _error_response(409, "revision_mismatch", str(exc) or "stale revision")

    try:
        from nanovision.cameras.registry import RevisionConflict as _CameraRevisionConflict
    except ImportError:
        pass
    else:
        app.add_exception_handler(_CameraRevisionConflict, revision_conflict_handler)

    try:
        from nanovision.rules.store import RevisionConflict as _RuleRevisionConflict
    except ImportError:
        pass
    else:
        app.add_exception_handler(_RuleRevisionConflict, revision_conflict_handler)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the NanoVision FastAPI application."""
    settings = settings or load_settings()
    app = FastAPI(title="NanoVision", version=__version__, lifespan=_lifespan_factory(settings))

    _register_middleware(app)
    _register_exception_handlers(app)

    api_prefix = "/api/v1"
    app.include_router(api_system.build_router(settings), prefix=api_prefix)
    app.include_router(api_onvif.build_router(settings), prefix=api_prefix)
    app.include_router(api_cameras.build_router(settings), prefix=api_prefix)
    app.include_router(api_rules.build_router(settings), prefix=api_prefix)
    app.include_router(api_events.build_router(settings), prefix=api_prefix)
    app.include_router(api_storage.build_router(settings), prefix=api_prefix)
    app.include_router(api_stream_ws.build_router(settings), prefix=api_prefix)
    app.include_router(ws.build_router(settings), prefix=api_prefix)
    # Optional routers (metrics, packs, reid, nvr): a module that fails to
    # import is skipped instead of blocking the boot.
    for _module, _attr in (
        ("nanovision.server.api_metrics", "build_router"),
        ("nanovision.server.api_packs", "build_router"),
        ("nanovision.server.api_reid", "build_router"),
        ("nanovision.server.api_nvr", "build_router"),
    ):
        try:
            _mod = import_module(_module)
        except ImportError:
            continue
        app.include_router(getattr(_mod, _attr)(settings), prefix=api_prefix)

    # Static frontend LAST: never shadows /api routes.
    mount_static(app)
    return app
