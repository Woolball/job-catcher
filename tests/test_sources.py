"""Job sources, tested offline against real (trimmed) responses recorded in tests/fixtures/."""

import asyncio
import json
from pathlib import Path

import pytest

from config import Config
from src import cache
from src.fetchers import adzuna, bundesagentur, http, jobicy, jobtech, thejobsapi
from src.fetchers.regions import place_includes_country

FIXTURES = Path(__file__).parent / "fixtures"
SWEDEN = {"name": "Sweden", "code": "se"}
GERMANY = {"name": "Germany", "code": "de"}
CANADA = {"name": "Canada", "code": "ca"}
SWITZERLAND = {"name": "Switzerland", "code": "ch"}
COMMON_KEYS = {"source", "title", "company", "location", "description", "date_posted", "apply_options"}


def load(name):
    return json.loads((FIXTURES / name).read_text())


@pytest.fixture
def recorded(monkeypatch):
    """Serve recorded responses instead of calling the internet; records the calls made."""
    calls = []

    async def fake_get_json(session, url, params=None, headers=None):
        calls.append((url, params))
        if "jobtechdev" in url:
            return load("jobtech_search.json")
        if url.endswith("/pc/v6/jobs"):
            return load("bundesagentur_search.json")
        if "/jobdetails/" in url:
            details = load("bundesagentur_details.json")
            if not url.endswith("MTM2NDQtMzA5MDA1LVM="):  # base64 of the one recorded reference number
                raise http.SourceError("HTTP 404")
            return details
        if "jobicy" in url:
            return load("jobicy_search.json")
        if "api.adzuna.com" in url:
            return load("adzuna_search.json")
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(http, "get_json", fake_get_json)
    return calls


def check_common_shape(jobs, source):
    assert jobs, "no jobs parsed"
    for j in jobs:
        assert set(j) == COMMON_KEYS
        assert j["source"] == source and j["title"]
        assert j["date_posted"][:2] == "20"  # an ISO date
        assert all(o["apply_link"].startswith("https://") for o in j["apply_options"])


def test_jobtech(recorded):
    jobs = asyncio.run(jobtech.search(None, "data analyst", SWEDEN, "Stockholm"))
    check_common_shape(jobs, "jobtech")
    assert len(jobs[0]["description"]) > 400
    assert jobs[0]["apply_options"][-1]["publisher"] == "Platsbanken"
    assert recorded[0][1]["q"] == "data analyst Stockholm"
    assert jobtech.supports(SWEDEN) and not jobtech.supports(GERMANY)


def test_bundesagentur_fetches_details_and_survives_failures(recorded):
    jobs = asyncio.run(bundesagentur.search(None, "Data Analyst", GERMANY, "Berlin"))
    check_common_shape(jobs, "bundesagentur")
    assert len(jobs) == 2
    without, with_details = jobs
    assert without["description"] == ""  # its details call failed: still listed, by title
    assert len(with_details["description"]) > 200
    assert with_details["apply_options"][0]["apply_link"].startswith("https://www.get-in-it.de")
    assert with_details["apply_options"][-1]["apply_link"].endswith("/jobdetail/13644-309005-S")
    assert recorded[0][1]["wo"] == "Berlin"


def test_jobicy_keeps_only_jobs_open_to_the_country(recorded):
    canada = asyncio.run(jobicy.search(None, "data analyst", CANADA, ""))
    check_common_shape(canada, "jobicy")
    assert len(canada) == 2 and canada[0]["location"].startswith("Remote (")
    assert "<" not in canada[0]["description"]
    assert asyncio.run(jobicy.search(None, "data analyst", SWITZERLAND, "")) == []


AUSTRALIA = {"name": "Australia", "code": "au"}


def test_adzuna_needs_a_key_and_credits_its_local_site(recorded, monkeypatch):
    assert not adzuna.supports(AUSTRALIA)  # no key configured
    monkeypatch.setattr(Config, "ADZUNA_APP_ID", "id")
    monkeypatch.setattr(Config, "ADZUNA_APP_KEY", "key")
    assert adzuna.supports(AUSTRALIA) and not adzuna.supports(SWEDEN)

    jobs = asyncio.run(adzuna.search(None, "marketing manager", AUSTRALIA, "Sydney"))
    check_common_shape(jobs, "adzuna")
    assert jobs[0]["title"] == "Marketing Manager"  # highlighting tags removed
    assert "&amp;" not in jobs[0]["description"] and "<strong>" not in jobs[0]["description"]
    url, params = recorded[0]
    assert url.endswith("/jobs/au/search/1") and params["where"] == "Sydney" and params["max_days_old"] == 30
    assert adzuna.attribution(AUSTRALIA) == {"label": "Adzuna", "url": "https://www.adzuna.com.au"}


def test_error_messages_never_contain_api_keys():
    class Boom:
        def get(self, url, params=None, headers=None):
            raise __import__("aiohttp").ClientConnectionError(f"{url}?app_key={params['app_key']}")

    with pytest.raises(http.SourceError) as error:
        asyncio.run(http.get_json(Boom(), "https://api.example/x", params={"app_key": "SECRET"}))
    assert "SECRET" not in str(error.value)


@pytest.mark.parametrize(
    ("place", "country", "expected"),
    [
        ("Anywhere", SWITZERLAND, True),
        ("EMEA", SWITZERLAND, True),
        ("APAC,  Europe", GERMANY, True),
        ("LATAM,  Canada,  USA", CANADA, True),
        ("LATAM,  Canada,  USA", SWITZERLAND, False),
        ("UK", {"name": "United Kingdom", "code": "gb"}, True),
        ("", SWITZERLAND, False),
    ],
)
def test_place_includes_country(place, country, expected):
    assert place_includes_country(place, country) is expected


class _Response:
    def __init__(self, status, payload=None):
        self.status, self.payload = status, payload

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def text(self):
        return "Too Many Requests"

    async def json(self, content_type=None):
        return self.payload


class _Session:
    def __init__(self, statuses):
        self.statuses, self.calls = list(statuses), 0

    def get(self, url, params=None, headers=None):
        self.calls += 1
        status = self.statuses.pop(0)
        return _Response(status, {"results": []} if status == 200 else None)


def test_too_many_requests_is_retried(monkeypatch):
    monkeypatch.setattr(http, "RETRY_DELAYS", (0.0, 0.0))
    session = _Session([429, 429, 200])
    assert asyncio.run(http.get_json(session, "https://api.example.test/search")) == {"results": []}
    assert session.calls == 3


def test_too_many_requests_gives_up_after_the_retries(monkeypatch):
    monkeypatch.setattr(http, "RETRY_DELAYS", (0.0,))
    session = _Session([429, 429])
    with pytest.raises(http.SourceError, match="HTTP 429"):
        asyncio.run(http.get_json(session, "https://api.example.test/search"))
    assert session.calls == 2


def test_thejobsapi(monkeypatch):
    """Canadian data analyst search. Only fields used by the source and short text excerpts are kept."""

    async def recorded(session, params, *, sample):
        assert not sample
        return 200, load("thejobsapi_search.json"), None

    monkeypatch.setattr(Config, "THEJOBSAPI_MODE", "account")
    monkeypatch.setattr(Config, "THEJOBSAPI_KEY", "offline")
    monkeypatch.setattr(cache, "_memory", {})
    monkeypatch.setattr(thejobsapi, "_get", recorded)
    jobs = asyncio.run(thejobsapi.search(None, "data analyst", CANADA, ""))
    check_common_shape(jobs, "thejobsapi")
    mcgill, vintri, insight = jobs
    assert mcgill["company"] == "McGill University" and mcgill["location"] == "Sherbrooke, QC"
    assert mcgill["date_posted"] == "2026-12-23T00:00:00+00:00"
    assert mcgill["description"].startswith("Please refer to the How to Apply")
    assert vintri["date_posted"] == "2026-12-23T05:41:25+00:00"  # no posting date, use first_seen_at
    assert [option["apply_link"] for option in vintri["apply_options"]] == [
        "https://secure.collage.co/jobs/vintri_technologies/67552",
        "https://secure.collage.co/jobs/vintri_technologies/67552/apply",
    ]
    assert len(insight["apply_options"]) == 1  # same posting and application URL
