from datetime import UTC, datetime, timedelta

import pandas as pd

from src.dates import filter_jobs_by_date, find_relative_date, parse_relative_date


def test_parse_relative_date():
    now = datetime(2026, 1, 15, tzinfo=UTC)
    assert parse_relative_date("3 days ago", now) == now - timedelta(days=3)
    assert parse_relative_date("1 week ago", now) == now - timedelta(weeks=1)
    assert parse_relative_date("12 hours ago", now) == now - timedelta(hours=12)
    assert parse_relative_date("30+ days ago", now) == now - timedelta(days=30)
    assert parse_relative_date("yesterday", now) == now - timedelta(days=1)
    assert parse_relative_date("Just posted", now) == now
    assert parse_relative_date(None, now) == now
    assert parse_relative_date("vor 3 Tagen", now) == now - timedelta(days=3)
    assert parse_relative_date("il y a 2 semaines", now) == now - timedelta(weeks=2)
    assert parse_relative_date("5 giorni fa", now) == now - timedelta(days=5)
    assert parse_relative_date("hace 1 mes", now) == now - timedelta(days=30)
    assert parse_relative_date("vor 4 Stunden", now) == now - timedelta(hours=4)
    assert parse_relative_date("Gestern", now) == now - timedelta(days=1)


def test_find_relative_date():
    assert find_relative_date(["Vollzeit", "vor 3 Tagen"]) == "vor 3 Tagen"
    assert find_relative_date(["Full-time"]) is None
    assert find_relative_date(None) is None


def test_filter_jobs_by_date_drops_old_and_undated_jobs():
    now = datetime.now(UTC)
    jobs = pd.DataFrame(
        {
            "title": ["new", "old", "undated"],
            "date_posted": [(now - timedelta(days=2)).isoformat(), (now - timedelta(days=10)).isoformat(), None],
        }
    )
    assert list(filter_jobs_by_date(jobs, 7, "date_posted")["title"]) == ["new"]
