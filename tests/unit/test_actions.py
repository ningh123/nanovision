"""Unit tests for the rule action runner."""

from __future__ import annotations

import dataclasses
import hashlib
import hmac
import json
import logging

import pytest

from nanovision.config import Settings
from nanovision.events.actions import ActionRunner, canonical_json
from nanovision.models import Camera, Event, Rule, RuleAction

JPEG_BYTES = b"\xff\xd8\xff\xe0fake-jpeg-bytes"


class FakeResponse:
    def __init__(self, status_code: int) -> None:
        self.status_code = status_code


class FakeHttp:
    """Injectable async http_post capturing calls; never touches the network.

    Mirrors the production contract: the runner passes the exact wire bytes
    via ``content=`` (so HMAC signatures can be verified against them).
    """

    def __init__(self, status_code: int = 200, exc: Exception | None = None) -> None:
        self.status_code = status_code
        self.exc = exc
        self.calls: list[dict] = []

    async def __call__(self, url, *, content=None, headers=None, timeout=None):
        self.calls.append({"url": url, "content": content, "headers": headers, "timeout": timeout})
        if self.exc is not None:
            raise self.exc
        return FakeResponse(self.status_code)


# --------------------------------------------------------------------------
# Fixtures / helpers
# --------------------------------------------------------------------------


def make_settings(tmp_path) -> Settings:
    return Settings(data_dir=tmp_path)


def make_camera() -> Camera:
    return Camera(name="Front Door", source_kind="synthetic", source_url="street")


def make_event(camera: Camera) -> Event:
    return Event(
        type="intrusion",
        title="Person in restricted zone",
        severity="high",
        camera_id=camera.id,
        camera_name=camera.name,
        rule_id="rule-1",
        rule_name="Perimeter",
        track_ids=[7],
    )


def make_rule(*actions: RuleAction) -> Rule:
    return Rule(name="Perimeter", type="intrusion", camera_id="cam-x", actions=list(actions))


def webhook_config(**overrides) -> dict:
    # Public literal IP: passes the SSRF guard without any DNS lookup
    # (the injected client never actually connects).
    config = {"url": "https://8.8.8.8/alarms", "headers": {"X-Trace": "t-1"}}
    config.update(overrides)
    return config


# --------------------------------------------------------------------------
# Banner / log
# --------------------------------------------------------------------------


def test_banner_is_skipped_as_client_side(tmp_path):
    runner = ActionRunner(make_settings(tmp_path))
    camera = make_camera()
    rule = make_rule(RuleAction(type="banner"))
    event = make_event(camera)

    reports = runner.execute(
        event,
        camera,
        rule,
        frame_provider=lambda _: pytest.fail(
            "frame provider must not be called for banner actions"
        ),
    )

    assert reports == [
        {"action_type": "banner", "index": 0, "state": "skipped", "detail": "client-side"}
    ]


def test_log_action_succeeds_and_logs(tmp_path, caplog):
    runner = ActionRunner(make_settings(tmp_path))
    camera = make_camera()
    rule = make_rule(RuleAction(type="log"))
    event = make_event(camera)

    with caplog.at_level(logging.INFO, logger="nanovision.events.actions"):
        reports = runner.execute(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "succeeded"
    assert reports[0]["action_type"] == "log"
    assert event.title in caplog.text


# --------------------------------------------------------------------------
# Snapshot
# --------------------------------------------------------------------------


def test_snapshot_writes_evidence_file(tmp_path):
    settings = make_settings(tmp_path)
    runner = ActionRunner(settings)
    camera = make_camera()
    rule = make_rule(RuleAction(type="snapshot"))
    event = make_event(camera)

    seen_cameras = []
    reports = runner.execute(
        event,
        camera,
        rule,
        frame_provider=lambda camera_id: seen_cameras.append(camera_id) or JPEG_BYTES,
    )

    assert seen_cameras == [camera.id]
    report = reports[0]
    assert report["state"] == "succeeded"

    expected = settings.evidence_dir / f"{event.id}-0.jpg"
    assert expected.read_bytes() == JPEG_BYTES
    # snapshot_path is relative to the data dir and set on the event
    assert event.snapshot_path == f"snapshots/evidence/{event.id}-0.jpg"
    assert settings.data_dir / event.snapshot_path == expected
    # no temp files left behind
    assert list(settings.evidence_dir.glob("*.tmp")) == []


def test_snapshot_without_frame_is_skipped(tmp_path):
    settings = make_settings(tmp_path)
    runner = ActionRunner(settings)
    camera = make_camera()
    rule = make_rule(RuleAction(type="snapshot"))
    event = make_event(camera)

    reports = runner.execute(event, camera, rule, frame_provider=lambda _: None)

    assert reports[0]["state"] == "skipped"
    assert "no frame" in reports[0]["detail"]
    assert event.snapshot_path is None
    assert not settings.evidence_dir.exists()


def test_snapshot_index_uses_action_position(tmp_path):
    settings = make_settings(tmp_path)
    runner = ActionRunner(settings)
    camera = make_camera()
    rule = make_rule(
        RuleAction(type="banner"),
        RuleAction(type="snapshot"),
        RuleAction(type="log"),
    )
    event = make_event(camera)

    reports = runner.execute(event, camera, rule, frame_provider=lambda _: JPEG_BYTES)

    assert [r["index"] for r in reports] == [0, 1, 2]
    assert (settings.evidence_dir / f"{event.id}-1.jpg").read_bytes() == JPEG_BYTES
    assert event.snapshot_path == f"snapshots/evidence/{event.id}-1.jpg"


# --------------------------------------------------------------------------
# Webhook (injected client)
# --------------------------------------------------------------------------


async def test_webhook_success_payload_and_signature(tmp_path):
    settings = make_settings(tmp_path)
    fake = FakeHttp(status_code=200)
    runner = ActionRunner(settings, http_post=fake)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config=webhook_config(secret="s3cret")))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "succeeded"
    assert reports[0]["detail"] == "HTTP 200"
    assert len(fake.calls) == 1
    call = fake.calls[0]
    assert call["url"].startswith("https://8.8.8.8/")
    assert call["timeout"] == 10.0  # default

    # The injected path receives the exact canonical bytes (content=body).
    body = call["content"]
    assert isinstance(body, bytes)
    assert body == canonical_json(json.loads(body))
    payload = json.loads(body)
    assert payload["schema_version"] == 1
    assert payload["event"]["id"] == event.id
    assert payload["event"]["title"] == event.title
    assert payload["camera"] == {"id": camera.id, "name": camera.name}
    assert payload["rule"] == {"id": rule.id, "name": rule.name, "type": rule.type}

    headers = call["headers"]
    assert headers["X-Trace"] == "t-1"  # config headers forwarded
    assert headers["Content-Type"] == "application/json"
    # signature covers exactly the bytes placed on the wire
    expected = hmac.new(b"s3cret", body, hashlib.sha256).hexdigest()
    assert headers["X-NV-Signature"] == f"sha256={expected}"


async def test_webhook_custom_timeout_and_non_2xx_fails(tmp_path):
    settings = make_settings(tmp_path)
    fake = FakeHttp(status_code=503)
    runner = ActionRunner(settings, http_post=fake)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config=webhook_config(timeout_seconds=2.5)))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert reports[0]["detail"] == "HTTP 503"
    assert fake.calls[0]["timeout"] == 2.5


async def test_webhook_exception_is_reported_as_failed(tmp_path):
    settings = make_settings(tmp_path)
    fake = FakeHttp(exc=RuntimeError("connection reset"))
    runner = ActionRunner(settings, http_post=fake)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config=webhook_config()))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert "connection reset" in reports[0]["detail"]


async def test_webhook_missing_url_fails(tmp_path):
    runner = ActionRunner(make_settings(tmp_path), http_post=FakeHttp())
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"headers": {}}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert "url" in reports[0]["detail"]


# --------------------------------------------------------------------------
# SSRF guard
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1/hook",
        "http://192.168.1.5/hook",
        "http://10.0.0.7/hook",
        "http://172.16.5.4/hook",
        "http://169.254.169.254/latest/meta-data",  # link-local (cloud metadata)
        "http://localhost/hook",
        "file:///etc/passwd",
    ],
)
async def test_ssrf_targets_are_blocked_without_network(tmp_path, url):
    fake = FakeHttp()
    runner = ActionRunner(make_settings(tmp_path), http_post=fake)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": url}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed", url
    assert "blocked" in reports[0]["detail"], url
    assert fake.calls == [], "no HTTP call may be attempted to blocked targets"


async def test_allow_private_opt_in_permits_loopback(tmp_path):
    """Per-action allow_private works ONLY with the deployment-level master
    switch enabled: Settings allow_private_webhooks AND the action
    flag must both be set."""
    fake = FakeHttp(status_code=204)
    settings = dataclasses.replace(make_settings(tmp_path), allow_private_webhooks=True)
    runner = ActionRunner(settings, http_post=fake)
    camera = make_camera()
    rule = make_rule(
        RuleAction(
            type="webhook",
            config={"url": "http://127.0.0.1:9000/hook", "allow_private": True},
        )
    )
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "succeeded"
    assert len(fake.calls) == 1


async def test_allow_private_requires_master_switch(tmp_path):
    """Default deployment: a rule author's allow_private flag is NOT enough —
    the guard stays on."""
    fake = FakeHttp(status_code=204)
    runner = ActionRunner(make_settings(tmp_path), http_post=fake)  # master switch off
    camera = make_camera()
    rule = make_rule(
        RuleAction(
            type="webhook",
            config={"url": "http://127.0.0.1:9000/hook", "allow_private": True},
        )
    )
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert "blocked" in reports[0]["detail"]
    assert fake.calls == [], "no HTTP call may be attempted when blocked"


# --------------------------------------------------------------------------
# SSRF guard: full refusal matrix (injectable resolver, no network)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "http://[::1]/hook",  # IPv6 loopback literal
        "http://0.0.0.0/hook",  # unspecified address
        "http://[::]/hook",  # unspecified IPv6
        "http://[fe80::1]/hook",  # IPv6 link-local
        "http://[fc00::1]/hook",  # IPv6 unique-local (private)
        "http://[::ffff:127.0.0.1]/hook",  # IPv4-mapped loopback must be unwrapped
        "http://[::ffff:10.0.0.9]/hook",  # IPv4-mapped private
    ],
)
async def test_ssrf_ipv6_literals_are_blocked(tmp_path, url):
    fake = FakeHttp()
    runner = ActionRunner(make_settings(tmp_path), http_post=fake)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": url}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed", url
    assert "blocked" in reports[0]["detail"], url
    assert fake.calls == [], "no HTTP call may be attempted to blocked targets"


async def test_ssrf_unresolvable_host_fails_closed(tmp_path):
    """A host that does not resolve is refused without any connection attempt."""
    fake = FakeHttp()
    runner = ActionRunner(
        make_settings(tmp_path),
        http_post=fake,
        resolver=lambda host: [],  # nothing resolves
    )
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": "http://cam.internal/hook"}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert "did not resolve" in reports[0]["detail"]
    assert fake.calls == []


async def test_ssrf_resolver_exception_fails_closed(tmp_path):
    def broken_resolver(host):
        raise OSError("dns server unreachable (simulated)")

    fake = FakeHttp()
    runner = ActionRunner(make_settings(tmp_path), http_post=fake, resolver=broken_resolver)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": "http://cam.internal/hook"}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert fake.calls == []


async def test_ssrf_dns_rebinding_mixed_records_blocked(tmp_path):
    """DNS rebinding with mixed records (public + private) must fail closed."""
    fake = FakeHttp()
    runner = ActionRunner(
        make_settings(tmp_path),
        http_post=fake,
        resolver=lambda host: ["8.8.8.8", "127.0.0.1"],  # attacker answer
    )
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": "http://rebind.evil/hook"}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert "127.0.0.1" in reports[0]["detail"]
    assert fake.calls == []


async def test_ssrf_clean_resolution_passes_guard(tmp_path):
    """A resolver returning only public addresses passes and the call proceeds."""
    fake = FakeHttp(status_code=200)
    runner = ActionRunner(
        make_settings(tmp_path),
        http_post=fake,
        resolver=lambda host: ["8.8.8.8", "1.2.3.4"],  # public answers only
    )
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": "http://hooks.example/hook"}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "succeeded"
    assert len(fake.calls) == 1


async def test_ssrf_toctou_residual_single_clean_lookup_not_rechecked(tmp_path):
    """Documented residual risk: the guard resolves once, the connect re-resolves.

    A rebinding attacker who flips DNS *between* guard resolution and the TCP
    connect is NOT caught (the request proceeds) - full pinning needs a custom
    transport / egress proxy. This test pins that documented behavior so a
    future change is a conscious decision, not an accident.
    """
    fake = FakeHttp(status_code=200)

    def flip_flop_resolver(host):
        # Always clean at guard time; the (real) connect would re-resolve and
        # could observe the flipped record - out of scope for this guard.
        return ["8.8.8.8"]

    runner = ActionRunner(make_settings(tmp_path), http_post=fake, resolver=flip_flop_resolver)
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": "http://rebind.evil/hook"}))
    event = make_event(camera)

    reports = await runner.execute_async(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "succeeded"
    assert len(fake.calls) == 1


# --------------------------------------------------------------------------
# Sync path
# --------------------------------------------------------------------------


def test_sync_execute_mixed_actions(tmp_path):
    settings = make_settings(tmp_path)
    runner = ActionRunner(settings)
    camera = make_camera()
    rule = make_rule(
        RuleAction(type="banner"),
        RuleAction(type="snapshot"),
        RuleAction(type="log"),
    )
    event = make_event(camera)

    reports = runner.execute(event, camera, rule, frame_provider=lambda _: JPEG_BYTES)

    assert [(r["action_type"], r["state"]) for r in reports] == [
        ("banner", "skipped"),
        ("snapshot", "succeeded"),
        ("log", "succeeded"),
    ]
    assert (settings.evidence_dir / f"{event.id}-1.jpg").exists()


def test_sync_webhook_ssrf_blocked_uses_no_network(tmp_path):
    runner = ActionRunner(make_settings(tmp_path))
    camera = make_camera()
    rule = make_rule(RuleAction(type="webhook", config={"url": "http://127.0.0.1/hook"}))
    event = make_event(camera)

    reports = runner.execute(event, camera, rule, frame_provider=None)

    assert reports[0]["state"] == "failed"
    assert "blocked" in reports[0]["detail"]
