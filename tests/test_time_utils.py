from __future__ import annotations

import unittest
from datetime import datetime
from zoneinfo import ZoneInfo

from juli.time_utils import (
    compute_next_run,
    format_time_context,
    format_timezone_label,
    get_current_period,
    is_in_quiet_hours,
)


class TimeUtilsTests(unittest.TestCase):
    def test_get_current_period(self) -> None:
        self.assertEqual(get_current_period(5), "morning")
        self.assertEqual(get_current_period(11), "morning")
        self.assertEqual(get_current_period(12), "afternoon")
        self.assertEqual(get_current_period(16), "afternoon")
        self.assertEqual(get_current_period(17), "evening")
        self.assertEqual(get_current_period(20), "evening")
        self.assertEqual(get_current_period(21), "night")
        self.assertEqual(get_current_period(0), "night")
        self.assertEqual(get_current_period(4), "night")

    def test_format_timezone_label_uses_ist(self) -> None:
        self.assertEqual(format_timezone_label("Asia/Kolkata"), "IST")
        self.assertEqual(format_timezone_label("Asia/Calcutta"), "IST")
        self.assertEqual(format_timezone_label("UTC"), "UTC")

    def test_time_context_mentions_ist_city_facts_traits_and_care(self) -> None:
        tz = ZoneInfo("Asia/Kolkata")
        ctx = format_time_context(
            datetime(2026, 12, 25, 23, 30, tzinfo=tz),
            "Asia/Kolkata",
            city="Mumbai",
            facts=[{"key": "name", "value": "Asha"}],
            personality_traits=[{"trait": "concise", "detail": "prefers short answers"}],
        )
        self.assertIn("IST", ctx)
        self.assertIn("Mumbai", ctx)
        self.assertIn("Asha", ctx)
        self.assertIn("concise", ctx)
        self.assertIn("dinner", ctx.lower())
        self.assertIn("sleep", ctx.lower())

    def test_compute_next_run_variants_and_midnight_rollover(self) -> None:
        ist = ZoneInfo("Asia/Kolkata")
        base = datetime(2026, 12, 25, 10, 0, tzinfo=ist)  # Friday

        once_dt = compute_next_run("once", "2026-12-25T19:00:00", "Asia/Kolkata", after=base)
        self.assertEqual(once_dt.astimezone(ist).hour, 19)

        daily_dt = compute_next_run("daily", "09:00", "Asia/Kolkata", after=base)
        self.assertEqual(daily_dt.astimezone(ist).day, 26)

        weekday_dt = compute_next_run("weekdays", "09:00", "Asia/Kolkata", after=base)
        self.assertEqual(weekday_dt.astimezone(ist).weekday(), 0)  # Monday Dec 28

        weekly_dt = compute_next_run("weekly", "SUN 08:30", "Asia/Kolkata", after=base)
        self.assertEqual(weekly_dt.astimezone(ist).weekday(), 6)

        cron_dt = compute_next_run("cron", "0 18 * * *", "Asia/Kolkata", after=base)
        self.assertEqual(cron_dt.astimezone(ist).day, 25)
        self.assertEqual(cron_dt.astimezone(ist).hour, 18)

        # Midnight rollover across year boundary in IST (DST-free +05:30).
        nye = datetime(2026, 12, 31, 23, 55, tzinfo=ist)
        next_day = compute_next_run("cron", "5 0 * * *", "Asia/Kolkata", after=nye)
        next_local = next_day.astimezone(ist)
        self.assertEqual((next_local.year, next_local.month, next_local.day, next_local.hour, next_local.minute), (2027, 1, 1, 0, 5))

    def test_is_in_quiet_hours_overnight_and_daytime(self) -> None:
        ist = ZoneInfo("Asia/Kolkata")
        self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 25, 23, 30, tzinfo=ist), "23:00", "07:00"))
        self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 26, 6, 59, tzinfo=ist), "23:00", "07:00"))
        self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 26, 7, 0, tzinfo=ist), "23:00", "07:00"))
        self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 25, 14, 0, tzinfo=ist), "23:00", "07:00"))
        self.assertTrue(is_in_quiet_hours(datetime(2026, 12, 25, 13, 30, tzinfo=ist), "13:00", "15:00"))
        self.assertFalse(is_in_quiet_hours(datetime(2026, 12, 25, 13, 30, tzinfo=ist), "12:00", "12:00"))


if __name__ == "__main__":
    unittest.main()
