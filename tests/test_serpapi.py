import asyncio
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

from config import Config
from src import cache
from src.fetchers import QuotaExceeded, serpapi

COUNTRY = {"name": "Switzerland", "code": "ch"}


def page(n, size=10, next_token=None, posted="2 days ago"):
    jobs = [
        {
            "title": f"Job {n}-{i}",
            "company_name": "Acme",
            "description": "desc",
            "detected_extensions": {"posted_at": posted},
            "apply_options": [{"title": "LinkedIn", "link": f"https://linkedin.com/jobs/{n}-{i}"}],
        }
        for i in range(size)
    ]
    return {"jobs_results": jobs, "serpapi_pagination": {"next_page_token": next_token} if next_token else {}}


@pytest.fixture(autouse=True)
def clear_cache():
    cache._memory.clear()


def fake_pages(monkeypatch, pages):
    calls = []

    async def fake_get_page(session, params):
        calls.append(dict(params))
        return pages[len(calls) - 1] if len(calls) <= len(pages) else None

    monkeypatch.setattr(serpapi, "_get_page", fake_get_page)
    return calls


def test_paginates_and_normalises(monkeypatch):
    calls = fake_pages(monkeypatch, [page(1, next_token="t"), page(2, size=4)])
    jobs = asyncio.run(serpapi.search(None, "data analyst", COUNTRY, ""))

    assert len(calls) == 2 and "hl" not in calls[0] and calls[1]["next_page_token"] == "t"
    assert calls[0]["location"] == "Switzerland" and calls[0]["gl"] == "ch"
    assert len(jobs) == 14
    first = jobs[0]
    assert first["source"] == "serpapi" and first["company"] == "Acme"
    assert first["apply_options"] == [{"publisher": "LinkedIn", "apply_link": "https://linkedin.com/jobs/1-0"}]


def test_stops_after_a_short_page(monkeypatch):
    calls = fake_pages(monkeypatch, [page(1, size=7, next_token="t"), page(2)])
    asyncio.run(serpapi.search(None, "x", COUNTRY, ""))
    assert len(calls) == 1  # fewer than 10 results: there is no point paying for page 2


def test_empty_town_search_widens_to_the_country(monkeypatch):
    calls = fake_pages(monkeypatch, [{"error": "Google hasn't returned any results for this query."}, page(1, size=3)])
    jobs = asyncio.run(serpapi.search(None, "x", COUNTRY, "Tinytown"))
    assert [c["location"] for c in calls] == ["Tinytown", "Switzerland"] and len(jobs) == 3


def test_empty_country_search_retries_with_its_largest_city(monkeypatch):
    nothing = {"error": "Google hasn't returned any results for this query."}
    calls = fake_pages(monkeypatch, [nothing, page(1, size=3)])
    jobs = asyncio.run(serpapi.search(None, "x", COUNTRY, ""))
    assert [c["location"] for c in calls] == ["Switzerland", "Zurich"] and calls[1]["gl"] == "ch"
    assert len(jobs) == 3


def test_no_results_anywhere_tries_each_place_then_rewords(monkeypatch, caplog):
    nothing = {"error": "Google hasn't returned any results for this query."}
    calls = fake_pages(monkeypatch, [nothing] * 5)
    with caplog.at_level("INFO"):
        assert asyncio.run(serpapi.search(None, "x", COUNTRY, "Tinytown")) == []
    assert [(c["q"], c["location"]) for c in calls] == [
        ("x", "Tinytown"),
        ("x", "Switzerland"),
        ("x", "Zurich"),
        ("x jobs", "Tinytown"),
    ]
    assert "nothing after 4 tries" in caplog.text


def test_a_title_google_finds_nothing_for_is_retried_with_the_word_jobs(monkeypatch, caplog):
    nothing = {"error": "Google hasn't returned any results for this query."}
    calls = fake_pages(monkeypatch, [nothing, nothing, page(1, size=3)])
    with caplog.at_level("INFO"):
        jobs = asyncio.run(serpapi.search(None, "product manager", COUNTRY, ""))
    assert [(c["q"], c["location"]) for c in calls] == [
        ("product manager", "Switzerland"),
        ("product manager", "Zurich"),
        ("product manager jobs", "Switzerland"),
    ]
    assert len(jobs) == 3
    assert "found jobs on try 3 of 3 (with 'jobs')" in caplog.text
    assert "product manager" not in caplog.text  # search text never reaches the logs


def test_every_served_country_has_a_largest_city():
    assert set(serpapi.LARGEST_CITY) == serpapi.SUPPORTED_COUNTRIES


def test_local_language_dates_are_read_from_plain_labels(monkeypatch):
    data = page(1, size=1)
    raw = data["jobs_results"][0]
    del raw["detected_extensions"]
    raw["extensions"] = ["Vollzeit", "vor 19 Tagen"]
    fake_pages(monkeypatch, [data])
    (job,) = asyncio.run(serpapi.search(None, "x", COUNTRY, ""))
    assert job["date_posted"][:10] == (datetime.now(UTC) - timedelta(days=19)).date().isoformat()


def test_daily_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(Config, "SERPAPI_DAILY_CALL_LIMIT", 0)
    with pytest.raises(QuotaExceeded):
        asyncio.run(serpapi._get_page(None, {}))


@pytest.mark.parametrize(
    ("statuses", "calls", "found"),
    [([200], 1, True), ([503, 200], 2, True), ([401], 1, False), ([500, 500, 500], 3, False)],
)
def test_only_passing_errors_are_retried_as_each_call_is_paid(monkeypatch, statuses, calls, found):
    class Response:
        def __init__(self, status):
            self.status = status

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def json(self):
            return page(1)

        async def text(self):
            return "error"

    answers = [Response(status) for status in statuses]
    session = SimpleNamespace(get=lambda url, params: answers.pop(0))
    result = asyncio.run(serpapi._get_page(session, {}, backoff_factor=0))
    assert result == (page(1) if found else None)
    assert cache.increment_daily("serpapi_calls", 0) == calls and answers == []


def test_only_countries_google_jobs_serves_are_searched():
    assert serpapi.supports(COUNTRY)
    assert not serpapi.supports({"name": "Sweden", "code": "se"})
