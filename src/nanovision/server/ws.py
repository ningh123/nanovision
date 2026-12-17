"""WebSocket endpoint ``/api/v1/ws`` (SPEC section 5).

On connect: token check, bus subscription, ``hello`` bootstrap. Then two tasks
run concurrently: a bus pump forwarding published messages (filtered by the
client's topic set) and a client reader handling ``ping`` /
``subscribe`` / ``unsubscribe``. Cleanup unsubscribes from the bus.
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

import anyio.to_thread
from fastapi import APIRouter
from fastapi.websockets import WebSocket, WebSocketDisconnect

from nanovision import __version__
from nanovision.clock import iso
from nanovision.config import Settings
from nanovision.events.bus import BusOverflowError

from .auth import ws_authorized
from .deps import AppState, serialize_camera, serialize_rule

log = logging.getLogger(__name__)

KNOWN_TOPICS: tuple[str, ...] = ("events", "cameras", "detections", "metrics")
_TOPIC_SET = set(KNOWN_TOPICS)


def _topic_of(message: dict[str, Any]) -> str:
    """Map a bus message type to one of the subscribable topics."""
    mtype = str(message.get("type", ""))
    if mtype.startswith("event"):
        return "events"
    if mtype.startswith("camera"):
        return "cameras"
    if mtype == "metrics" or mtype.startswith("metrics"):
        return "metrics"
    return "detections"


async def _build_hello(state: AppState) -> dict[str, Any]:
    """Bootstrap payload; database reads run in a worker thread."""
    cameras: list[dict[str, Any]] = []
    rules: list[dict[str, Any]] = []
    events_open = 0
    if state.registry is not None:
        try:
            cams = await anyio.to_thread.run_sync(state.registry.list)
            cameras = [serialize_camera(c, state.registry) for c in cams]
        except Exception:
            log.exception("hello: registry.list failed")
    if state.rule_store is not None:
        try:
            found = await anyio.to_thread.run_sync(state.rule_store.list)
            rules = [serialize_rule(r) for r in found]
        except Exception:
            log.exception("hello: rule_store.list failed")
    if state.event_store is not None:
        try:
            events_open = await anyio.to_thread.run_sync(state.event_store.count_open)
        except Exception:
            log.exception("hello: event_store.count_open failed")
    device = state.device_name or state.device_resolved
    return {
        "v": 1,
        "type": "hello",
        "ts": iso(),
        "version": __version__,
        "device": device,
        "cameras": cameras,
        "rules": rules,
        "events_open": events_open,
    }


def build_router(settings: Settings) -> APIRouter:
    """Build the websocket router (token enforced via header or ?token=)."""
    router = APIRouter(tags=["ws"])

    @router.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket) -> None:
        await websocket.accept()
        if not ws_authorized(websocket, settings):
            await websocket.close(code=1008, reason="unauthorized")
            return
        state: AppState | None = getattr(websocket.app.state, "nanovision", None)
        if state is None:
            await websocket.close(code=1011, reason="server not initialized")
            return

        bus = state.bus
        session: dict[str, Any] = {
            "sub_id": bus.subscribe() if bus is not None else None,
            "topics": set(_TOPIC_SET),
        }

        async def resubscribe(requested: list[Any]) -> None:
            topics = {str(t) for t in requested if str(t) in _TOPIC_SET}
            if not topics:
                topics = set(_TOPIC_SET)
            if bus is not None and session["sub_id"] is not None:
                try:
                    bus.unsubscribe(session["sub_id"])
                except Exception:
                    log.exception("ws: unsubscribe failed during resubscribe")
                session["sub_id"] = bus.subscribe()
            session["topics"] = topics

        async def pump() -> None:
            """Forward bus messages matching the client's topics."""
            while True:
                # Re-read the subscriber id every iteration: a "subscribe"/
                # "unsubscribe" command swaps session["sub_id"] for a fresh
                # bus subscription, and polling a stale id would busy-spin
                # (bus.next returns None immediately for unknown subscribers).
                sub_id = session["sub_id"]
                try:
                    message = await bus.next(sub_id, timeout=1.0)
                except (BusOverflowError, OverflowError):
                    # Subscriber queue overflowed: client is too slow. The bus
                    # signals this with BusOverflowError (close 1013 so the
                    # client reconnects and resyncs via the hello bootstrap).
                    try:
                        await websocket.close(code=1013, reason="slow consumer")
                    except Exception:
                        pass
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("ws: bus pump error")
                    await asyncio.sleep(0.5)
                    continue
                if message is None:
                    # Timeout (or transient unknown-subscriber window): yield
                    # to the loop so a burst of immediate Nones can never
                    # starve other tasks.
                    await asyncio.sleep(0.02)
                    continue
                if _topic_of(message) not in session["topics"]:
                    continue
                try:
                    await websocket.send_json(message)
                except Exception:
                    return  # socket closed; reader teardown handles cleanup

        async def reader() -> None:
            """Handle client commands until disconnect."""
            while True:
                raw = await websocket.receive_text()
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError:
                    await websocket.send_json(
                        {"v": 1, "type": "error", "ts": iso(), "message": "invalid JSON"}
                    )
                    continue
                if not isinstance(data, dict):
                    continue
                mtype = data.get("type")
                if mtype == "ping":
                    await websocket.send_json({"v": 1, "type": "pong", "ts": iso()})
                elif mtype == "subscribe":
                    await resubscribe(list(data.get("topics") or []))
                elif mtype == "unsubscribe":
                    await resubscribe([])
                else:
                    await websocket.send_json(
                        {"v": 1, "type": "error", "ts": iso(), "message": f"unknown type: {mtype!r}"}
                    )

        tasks: list[asyncio.Task] = []
        try:
            # Hello must reach the client before any bus messages: subscribe
            # happened above, but the pump only starts after the bootstrap.
            await _hello_send(websocket, state)
            if bus is not None:
                tasks.append(asyncio.create_task(pump()))
            tasks.append(asyncio.create_task(reader()))
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, WebSocketDisconnect):
                    log.warning("ws: task ended with %s: %s", type(exc).__name__, exc)
        except WebSocketDisconnect:
            pass
        except Exception:
            log.exception("ws: session error")
        finally:
            for task in tasks:
                task.cancel()
            if bus is not None and session["sub_id"] is not None:
                try:
                    bus.unsubscribe(session["sub_id"])
                except Exception:
                    pass
            try:
                await websocket.close()
            except Exception:
                pass

    return router


async def _hello_send(websocket: WebSocket, state: AppState) -> None:
    hello = await _build_hello(state)
    await websocket.send_json(hello)
