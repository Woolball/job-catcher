import asyncio

import pytest

from config import Config
from src import cache
from src.fetchers import QuotaExceeded, serpapi

COUNTRY = {"name": "Switzerland", "code": "ch"}


def page(n, next_token=None):
    jobs = [
        {
            "title": f"Job {n}",
            "company_name": "Acme",
            "description": "desc",
            "detected_extensions": {"posted_at": "2 days ago"},
            "apply_options": [{"title": "LinkedIn", "link": f"https://linkedin.com/jobs/{n}"}],
        }
    ]
    return {"jobs_results": jobs, "serpapi_pagination": {"next_page_token": next_token} if next_token else {}}


@pytest.fixture(autouse=True)
def clear_cache():
    cache._memory.clear()


def test_fetch_paginates_caches_and_maps_columns(monkeypatch):
    calls = []

    async def fake_get_page(session, params):
        calls.append(dict(params))
        return page(len(calls), next_token="t" if len(calls) < 2 else None)

    monkeypatch.setattr(serpapi, "_get_page", fake_get_page)
    df = asyncio.run(serpapi.fetch_jobs(["data analyst"], COUNTRY, "", "week"))

    assert len(calls) == 2 and "hl" not in calls[0] and calls[1]["next_page_token"] == "t"
    assert list(df["title"]) == ["Job 1", "Job 2"]
    assert df.iloc[0]["company"] == "Acme"
    assert df.iloc[0]["apply_options"] == [{"publisher": "LinkedIn", "apply_link": "https://linkedin.com/jobs/1"}]

    asyncio.run(serpapi.fetch_jobs(["data analyst"], COUNTRY, "", "week"))
    assert len(calls) == 2  # second identical search served from cache


def test_old_jobs_are_filtered_out(monkeypatch):
    async def fake_get_page(session, params):
        data = page(1)
        data["jobs_results"][0]["detected_extensions"]["posted_at"] = "3 weeks ago"
        return data

    monkeypatch.setattr(serpapi, "_get_page", fake_get_page)
    assert asyncio.run(serpapi.fetch_jobs(["x"], COUNTRY, "", "week")).empty


def test_local_language_dates_are_read_from_plain_labels(monkeypatch):
    async def fake_get_page(session, params):
        data = page(1)
        job = data["jobs_results"][0]
        del job["detected_extensions"]
        job["extensions"] = ["Vollzeit", "vor 19 Tagen"]
        return data

    monkeypatch.setattr(serpapi, "_get_page", fake_get_page)
    assert asyncio.run(serpapi.fetch_jobs(["x"], COUNTRY, "", "week")).empty  # 19 days old
    cache._memory.clear()
    assert len(asyncio.run(serpapi.fetch_jobs(["x"], COUNTRY, "", "month"))) == 1


def test_daily_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(Config, "SERPAPI_DAILY_CALL_LIMIT", 0)
    with pytest.raises(QuotaExceeded):
        asyncio.run(serpapi.fetch_jobs(["x"], COUNTRY, "", "week"))
