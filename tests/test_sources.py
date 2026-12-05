"""Each free source, tested offline against real (trimmed) responses recorded in tests/fixtures/."""

import asyncio
import json
from pathlib import Path

import pytest

from src.fetchers import bundesagentur, http, jobicy, jobtech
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
