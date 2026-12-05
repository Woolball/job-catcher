from datetime import UTC, datetime, timedelta

from src.dates import filter_jobs_by_date, find_relative_date, parse_date, parse_relative_date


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
    jobs = [
        {"title": "new", "date_posted": (now - timedelta(days=2)).isoformat()},
        {"title": "old", "date_posted": (now - timedelta(days=10)).isoformat()},
        {"title": "undated", "date_posted": None},
        {"title": "unreadable", "date_posted": "soon"},
    ]
    assert [job["title"] for job in filter_jobs_by_date(jobs, 7)] == ["new"]


def test_parse_date_reads_the_formats_sources_send():
    utc = datetime(2026, 11, 28, 10, 0, tzinfo=UTC)
    assert parse_date("2026-11-28T10:00:00Z") == utc
    assert parse_date("2026-11-28T10:00:00") == utc  # no time zone = UTC
    assert parse_date("2026-11-28 11:00:00+01:00") == utc
    assert parse_date("Sat, 28 Nov 2026 10:00:00 GMT") == utc
    assert parse_date("2026-11-28") == datetime(2026, 11, 28, tzinfo=UTC)
    assert parse_date(None) is None and parse_date("") is None and parse_date("2026-13-45") is None
