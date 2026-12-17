"""Rule schema v2 model validation: resolve_mode, escalation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from nanovision.models import SEVERITY_ORDER, Escalation, Event, Rule


def make_rule(**overrides) -> Rule:
    body: dict = {
        "name": "Gate watch",
        "type": "camera_offline",
        "camera_id": "cam-1",
    }
    body.update(overrides)
    return Rule(**body)


# --------------------------------------------------------------------------
# Defaults
# --------------------------------------------------------------------------


def test_rule_v2_defaults():
    rule = make_rule()
    assert rule.resolve_mode == "manual"
    assert rule.escalation == []
    assert rule.pack_id is None
    assert rule.template_id is None


def test_resolve_mode_values():
    assert make_rule(resolve_mode="auto").resolve_mode == "auto"
    assert make_rule(resolve_mode="manual").resolve_mode == "manual"
    with pytest.raises(ValidationError):
        make_rule(resolve_mode="Auto")  # case-sensitive whitelist
    with pytest.raises(ValidationError):
        make_rule(resolve_mode="never")
    with pytest.raises(ValidationError):
        make_rule(resolve_mode=None)


def test_pack_and_template_ids():
    rule = make_rule(pack_id="ppe", template_id="tpl.ppe_missing.v1")
    assert rule.pack_id == "ppe"
    assert rule.template_id == "tpl.ppe_missing.v1"


def test_model_dump_shapes_for_storage():
    rule = make_rule(
        resolve_mode="auto",
        escalation=[{"after_seconds": 5, "severity": "high"}],
        pack_id="ppe",
        template_id="tpl.ppe_missing.v1",
    )
    data = rule.model_dump()
    assert data["resolve_mode"] == "auto"
    assert data["escalation"] == [{"after_seconds": 5, "severity": "high"}]
    assert data["pack_id"] == "ppe" and data["template_id"] == "tpl.ppe_missing.v1"


# --------------------------------------------------------------------------
# Escalation ladder validation
# --------------------------------------------------------------------------


def test_escalation_valid_ladder():
    rule = make_rule(
        escalation=[
            {"after_seconds": 10, "severity": "high"},
            {"after_seconds": 60, "severity": "critical"},
        ]
    )
    assert [e.severity for e in rule.escalation] == ["high", "critical"]
    assert [e.after_seconds for e in rule.escalation] == [10, 60]


def test_escalation_max_four_entries():
    ladder = [{"after_seconds": i + 1, "severity": "low"} for i in range(4)]
    assert len(make_rule(escalation=ladder).escalation) == 4
    too_many = [{"after_seconds": i + 1, "severity": "low"} for i in range(5)]
    with pytest.raises(ValidationError):
        make_rule(escalation=too_many)


@pytest.mark.parametrize("bad_seconds", [0, -1, 1.5, "soon", None])
def test_escalation_after_seconds_must_be_positive_int(bad_seconds):
    with pytest.raises(ValidationError):
        Escalation(after_seconds=bad_seconds, severity="high")


def test_escalation_after_seconds_accepts_positive_int():
    assert Escalation(after_seconds=1, severity="info").after_seconds == 1
    assert Escalation(after_seconds=86400, severity="critical").after_seconds == 86400


@pytest.mark.parametrize("bad_severity", ["urgent", "HIGH", "", None, 3])
def test_escalation_severity_whitelist(bad_severity):
    with pytest.raises(ValidationError):
        Escalation(after_seconds=5, severity=bad_severity)


def test_escalation_rejects_unknown_keys():
    with pytest.raises(ValidationError) as excinfo:
        make_rule(escalation=[{"after_seconds": 5, "severity": "high", "bogus": True}])
    message = str(excinfo.value)
    assert "bogus" in message  # clear error names the offending key


def test_escalation_rejects_missing_fields():
    with pytest.raises(ValidationError):
        make_rule(escalation=[{"after_seconds": 5}])  # severity missing
    with pytest.raises(ValidationError):
        make_rule(escalation=[{"severity": "high"}])  # after_seconds missing


def test_escalation_rejects_non_list_shapes():
    with pytest.raises(ValidationError):
        make_rule(escalation={"after_seconds": 5, "severity": "high"})
    with pytest.raises(ValidationError):
        make_rule(escalation=["high"])


def test_escalation_entries_must_be_dicts():
    with pytest.raises(ValidationError):
        make_rule(escalation=[42])


def test_severity_order_is_the_escalation_ranking():
    # The engine compares SEVERITY_ORDER ranks; the ladder itself may list any
    # order (spec allows it) — the ranking contract lives here.
    assert (
        SEVERITY_ORDER["info"]
        < SEVERITY_ORDER["low"]
        < SEVERITY_ORDER["medium"]
        < SEVERITY_ORDER["high"]
        < SEVERITY_ORDER["critical"]
    )
    ladder = [
        {"after_seconds": 10, "severity": "critical"},  # unusual order: allowed
        {"after_seconds": 20, "severity": "low"},
    ]
    assert len(make_rule(escalation=ladder).escalation) == 2


# --------------------------------------------------------------------------
# Event state machine contract
# --------------------------------------------------------------------------


def test_event_resolved_state_is_valid_and_terminal_literal():
    event = Event(type="intrusion", title="t", state="resolved")
    assert event.state == "resolved"


def test_event_state_whitelist():
    for state in ("open", "acked", "closed", "resolved"):
        assert Event(type="intrusion", title="t", state=state).state == state
    with pytest.raises(ValidationError):
        Event(type="intrusion", title="t", state="resloved")
    with pytest.raises(ValidationError):
        Event(type="intrusion", title="t", state=None)


def test_event_to_api_with_resolved_state():
    event = Event(type="intrusion", title="t", state="resolved", ended_at=1.5, closed_at=2.5)
    data = event.to_api()
    assert data["state"] == "resolved"
    assert isinstance(data["started_at"], str)  # RFC 3339 on the API boundary
