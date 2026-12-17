"""Rule schedule evaluation (pure).

A rule may carry an optional :class:`~nanovision.models.Schedule` restricting
when it is armed. Interpretation:

- ``timezone``: ``"local"`` uses the system local timezone; any other value is
  treated as an IANA timezone name via :mod:`zoneinfo` (invalid names degrade
  gracefully to system local with a warning).
- ``days``: ISO weekdays (1=Monday .. 7=Sunday); empty means all days.
- ``windows``: ``HH:MM`` ranges; empty means always active. A window whose
  ``end <= start`` crosses midnight and *belongs to its start day*, so the
  day filter is applied to the day the window started.
- ``exceptions``: per-date overrides. A matching date replaces the regular
  schedule entirely; an exception with empty windows makes the rule inactive
  all day.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from ..models import Schedule, TimeWindow

log = logging.getLogger(__name__)

__all__ = ["schedule_is_active"]

_LOCAL = "local"
_MINUTES_PER_DAY = 24 * 60


def _system_tz() -> str:
    """Return the system local timezone name (best effort)."""
    return str(datetime.now().astimezone().tzinfo)


def _resolve_tz(name: str):
    """Resolve a schedule timezone name into a tzinfo, degrading to local."""
    if not name or name == _LOCAL:
        return datetime.now().astimezone().tzinfo
    try:
        return ZoneInfo(name)
    except Exception:  # invalid IANA name / no tzdata entry
        log.warning("unknown schedule timezone %r; falling back to system local", name)
        return datetime.now().astimezone().tzinfo


def _parse_window(window: TimeWindow) -> tuple[float, float] | None:
    """Parse a ``HH:MM`` window into minutes-of-day; None when malformed."""
    try:
        sh, sm = window.start.split(":")
        eh, em = window.end.split(":")
        start = int(sh) * 60 + int(sm)
        end = int(eh) * 60 + int(em)
    except (ValueError, AttributeError):
        return None
    for value in (int(sh), int(eh)):
        if not 0 <= value <= 23:
            return None
    for value in (int(sm), int(em)):
        if not 0 <= value <= 59:
            return None
    return float(start), float(end)


def _time_in_window(bounds: tuple[float, float], minutes: float) -> bool:
    """Time-of-day containment; ``end <= start`` crosses midnight."""
    start, end = bounds
    if end <= start:
        return minutes >= start or minutes < end
    return start <= minutes < end


def _day_matches(days: list[int], day: date) -> bool:
    """ISO weekday filter; empty list means every day."""
    return not days or day.isoweekday() in days


def schedule_is_active(schedule: Schedule | None, now: datetime | None = None) -> bool:
    """Return True when ``schedule`` covers the instant ``now``.

    ``schedule=None`` is always active. ``now`` may be aware or naive; a naive
    datetime is interpreted as wall-clock time in the schedule's timezone.
    When ``now`` is omitted the current local time is used.
    """
    if schedule is None:
        return True
    tz = _resolve_tz(schedule.timezone)
    dt = now if now is not None else datetime.now().astimezone()
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=tz)
    local = dt.astimezone(tz)
    today = local.date()
    minutes = local.hour * 60 + local.minute + local.second / 60.0 + local.microsecond / 6e7

    # Exceptions replace the whole day (including the weekday filter).
    for exc in schedule.exceptions:
        try:
            exc_date = date.fromisoformat(exc.date)
        except ValueError:
            continue
        if exc_date == today:
            if not exc.windows:
                return False  # explicitly inactive all day
            bounds = [_parse_window(w) for w in exc.windows]
            return any(b is not None and _time_in_window(b, minutes) for b in bounds)

    # The early-morning tail of yesterday's exception window belongs to it.
    yesterday = today - timedelta(days=1)
    for exc in schedule.exceptions:
        try:
            exc_date = date.fromisoformat(exc.date)
        except ValueError:
            continue
        if exc_date != yesterday:
            continue
        for w in exc.windows:
            bounds = _parse_window(w)
            if bounds and bounds[1] <= bounds[0] and minutes < bounds[1]:
                return True

    days = list(schedule.days)
    if not schedule.windows:
        return _day_matches(days, today)
    for window in schedule.windows:
        bounds = _parse_window(window)
        if bounds is None:
            continue
        start, end = bounds
        if end <= start:
            # Midnight-crossing window: evening part belongs to today,
            # morning tail belongs to the start day (yesterday).
            if minutes >= start and _day_matches(days, today):
                return True
            if minutes < end and _day_matches(days, yesterday):
                return True
        elif start <= minutes < end and _day_matches(days, today):
            return True
    return False
