"""Unit tests for nanovision.rules.schedule (all timestamps fixed)."""

from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from nanovision.models import Schedule, ScheduleException, TimeWindow
from nanovision.rules.schedule import schedule_is_active


def ts(y, m, d, hh, mm, tz=UTC):
    """Unix timestamp for a wall-clock time in ``tz`` (UTC by default)."""
    return datetime(y, m, d, hh, mm, tzinfo=tz)


def iso_days(y, m, d):
    """ISO weekday of a date (sanity helper for readable tests)."""
    return datetime(y, m, d).isoweekday()


class TestBasics:
    def test_none_schedule_is_always_active(self):
        assert schedule_is_active(None, ts(2026, 1, 5, 12, 0)) is True

    def test_default_schedule_is_always_active(self):
        s = Schedule()
        assert schedule_is_active(s, ts(2026, 1, 5, 3, 0)) is True
        assert schedule_is_active(s, ts(2026, 1, 10, 23, 59)) is True

    def test_now_none_returns_bool(self):
        assert isinstance(schedule_is_active(Schedule()), bool)
        assert isinstance(schedule_is_active(Schedule(days=[1, 2, 3, 4, 5, 6, 7])), bool)

    def test_invalid_timezone_falls_back_gracefully(self):
        s = Schedule(timezone="Mars/Olympus_Mons")
        # Must not raise; day-of-week still evaluated in the fallback zone.
        assert isinstance(schedule_is_active(s, ts(2026, 1, 5, 12, 0)), bool)

    def test_monday_sanity(self):
        assert iso_days(2026, 1, 5) == 1  # Monday
        assert iso_days(2026, 1, 4) == 7  # Sunday


class TestWindows:
    def test_simple_window_boundaries(self):
        s = Schedule(timezone="UTC", windows=[TimeWindow(start="09:00", end="17:00")])
        assert schedule_is_active(s, ts(2026, 1, 5, 9, 0))  # inclusive start
        assert schedule_is_active(s, ts(2026, 1, 5, 12, 30))
        assert not schedule_is_active(s, ts(2026, 1, 5, 8, 59))
        assert not schedule_is_active(s, ts(2026, 1, 5, 17, 0))  # exclusive end

    def test_midnight_crossing_window(self):
        s = Schedule(timezone="UTC", windows=[TimeWindow(start="22:00", end="06:00")])
        assert schedule_is_active(s, ts(2026, 1, 5, 23, 0))
        assert schedule_is_active(s, ts(2026, 1, 6, 3, 0))  # tail after midnight
        assert schedule_is_active(s, ts(2026, 1, 6, 5, 59))
        assert not schedule_is_active(s, ts(2026, 1, 5, 21, 59))
        assert not schedule_is_active(s, ts(2026, 1, 5, 12, 0))
        assert not schedule_is_active(s, ts(2026, 1, 6, 6, 0))

    def test_end_equals_start_covers_full_day(self):
        s = Schedule(timezone="UTC", windows=[TimeWindow(start="00:00", end="00:00")])
        assert schedule_is_active(s, ts(2026, 1, 5, 0, 0))
        assert schedule_is_active(s, ts(2026, 1, 5, 12, 0))
        assert schedule_is_active(s, ts(2026, 1, 5, 23, 59))


class TestWeekdayFilter:
    def test_days_only(self):
        s = Schedule(timezone="UTC", days=[1])  # Monday
        assert schedule_is_active(s, ts(2026, 1, 5, 12, 0))  # Monday
        assert not schedule_is_active(s, ts(2026, 1, 6, 12, 0))  # Tuesday
        assert not schedule_is_active(s, ts(2026, 1, 4, 12, 0))  # Sunday

    def test_days_with_window(self):
        s = Schedule(timezone="UTC", days=[1], windows=[TimeWindow(start="09:00", end="17:00")])
        assert schedule_is_active(s, ts(2026, 1, 5, 10, 0))
        assert not schedule_is_active(s, ts(2026, 1, 5, 8, 0))  # Monday but outside window
        assert not schedule_is_active(s, ts(2026, 1, 6, 10, 0))  # in window, wrong day

    def test_crossing_window_belongs_to_start_day(self):
        s = Schedule(timezone="UTC", days=[1], windows=[TimeWindow(start="22:00", end="06:00")])
        assert schedule_is_active(s, ts(2026, 1, 5, 23, 0))  # Monday evening
        assert schedule_is_active(s, ts(2026, 1, 6, 3, 0))  # Tuesday 03:00, started Monday
        assert not schedule_is_active(s, ts(2026, 1, 7, 3, 0))  # Wednesday 03:00, started Tuesday
        assert not schedule_is_active(s, ts(2026, 1, 6, 23, 0))  # Tuesday evening


class TestTimezones:
    def test_shanghai_shifts_weekday(self):
        # 2026-01-04 20:00 UTC == 2026-01-05 04:00 Asia/Shanghai (Monday).
        moment = ts(2026, 1, 4, 20, 0)
        assert schedule_is_active(Schedule(days=[1], timezone="Asia/Shanghai"), moment)
        assert not schedule_is_active(Schedule(days=[1], timezone="UTC"), moment)

    def test_shanghai_window(self):
        s = Schedule(timezone="Asia/Shanghai", windows=[TimeWindow(start="09:00", end="18:00")])
        # Shanghai 10:00 == UTC 02:00.
        assert schedule_is_active(s, ts(2026, 1, 5, 2, 0))
        # Shanghai 08:59 == UTC 00:59.
        assert not schedule_is_active(s, ts(2026, 1, 5, 0, 59))

    def test_naive_now_interpreted_in_schedule_tz(self):
        s = Schedule(timezone="Asia/Shanghai", windows=[TimeWindow(start="09:00", end="18:00")])
        naive = datetime(2026, 1, 5, 10, 0)  # Shanghai wall clock
        assert schedule_is_active(s, naive)
        naive_off = datetime(2026, 1, 5, 7, 0)
        assert not schedule_is_active(s, naive_off)

    def test_aware_now_converted_from_other_zone(self):
        s = Schedule(timezone="Asia/Shanghai", windows=[TimeWindow(start="09:00", end="18:00")])
        ny = ts(2026, 1, 4, 21, 0, tz=ZoneInfo("America/New_York"))  # Shanghai Mon 10:00
        assert schedule_is_active(s, ny)


class TestExceptions:
    def test_exception_empty_windows_disables_day(self):
        s = Schedule(
            timezone="UTC",
            days=[1],
            windows=[TimeWindow(start="09:00", end="17:00")],
            exceptions=[ScheduleException(date="2026-01-05", windows=[])],
        )
        assert not schedule_is_active(s, ts(2026, 1, 5, 10, 0))  # holiday Monday
        assert schedule_is_active(s, ts(2026, 1, 12, 10, 0))  # normal Monday

    def test_exception_windows_override_regular(self):
        s = Schedule(
            timezone="UTC",
            days=[1],
            windows=[TimeWindow(start="09:00", end="17:00")],
            exceptions=[ScheduleException(date="2026-01-05", windows=[TimeWindow(start="12:00", end="14:00")])],
        )
        assert schedule_is_active(s, ts(2026, 1, 5, 13, 0))
        assert not schedule_is_active(s, ts(2026, 1, 5, 10, 0))  # regular window suppressed
        assert not schedule_is_active(s, ts(2026, 1, 5, 15, 0))

    def test_exception_on_other_date_ignored(self):
        s = Schedule(
            timezone="UTC",
            days=[1],
            windows=[TimeWindow(start="09:00", end="17:00")],
            exceptions=[ScheduleException(date="2026-01-06", windows=[])],
        )
        assert schedule_is_active(s, ts(2026, 1, 5, 10, 0))

    def test_exception_applies_regardless_of_weekday(self):
        s = Schedule(
            timezone="UTC",
            days=[1],  # Mondays only
            exceptions=[ScheduleException(date="2026-01-10", windows=[TimeWindow(start="08:00", end="09:00")])],
        )
        # 2026-01-10 is a Saturday; the exception opens it anyway.
        assert schedule_is_active(s, ts(2026, 1, 10, 8, 30))
        assert not schedule_is_active(s, ts(2026, 1, 10, 10, 0))
