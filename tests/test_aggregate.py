"""The multi-source layer: parallel sources, caching, failure isolation, merging and coverage stats."""

import asyncio
from types import SimpleNamespace

import pandas as pd
import pytest

from src import cache
from src.fetchers import QuotaExceeded, aggregate, job
from src.utils import process_job_dataframe

COUNTRY = {"name": "Switzerland", "code": "ch"}
TODAY = pd.Timestamp.now(tz="UTC").isoformat()


@pytest.fixture(autouse=True)
def clear_cache():
    cache._memory.clear()


def fake_source(name, jobs=None, error=None, countries=None):
    calls = []

    async def search(session, term, country, region):
        calls.append(term)
        if error:
            raise error
        return jobs or []

    return SimpleNamespace(
        NAME=name, search=search, calls=calls, supports=lambda c: countries is None or c["code"] in countries
    )


def ad(source, title, company, description="", link=None):
    link = link or f"https://{source}.example/{title.replace(' ', '-')}"
    return job(source, title, company, "Zurich", description, TODAY, [{"publisher": source, "apply_link": link}])


def test_sources_run_for_supported_countries_and_failures_are_isolated():
    good = fake_source("good", [ad("good", "Data Analyst", "Acme")])
    broken = fake_source("broken", error=RuntimeError("API changed"))
    elsewhere = fake_source("elsewhere", [ad("elsewhere", "X", "Y")], countries={"se"})
    jobs = asyncio.run(aggregate.fetch_all(["data analyst"], COUNTRY, "", [good, broken, elsewhere]))
    assert [j["title"] for j in jobs] == ["Data Analyst"]
    assert elsewhere.calls == []


def test_results_are_cached_per_source_and_term():
    source = fake_source("s", [ad("s", "Data Analyst", "Acme")])
    for _ in range(2):
        asyncio.run(aggregate.fetch_all(["data analyst"], COUNTRY, "", [source]))
    assert source.calls == ["data analyst"]


def test_paid_budget_exhaustion_falls_back_to_free_sources():
    paid = fake_source("paid", error=QuotaExceeded("budget"))
    free = fake_source("free", [ad("free", "Data Analyst", "Acme")])
    assert len(asyncio.run(aggregate.fetch_all(["x"], COUNTRY, "", [paid, free]))) == 1
    with pytest.raises(QuotaExceeded):
        asyncio.run(aggregate.fetch_all(["y"], COUNTRY, "", [paid]))


def test_merge_keeps_fullest_description_every_link_and_every_source():
    raw = pd.DataFrame(
        [
            ad("serpapi", "Data Analyst", "Acme AG", "short", "https://linkedin.com/jobs/1"),
            ad(
                "jobtech", "Data Analyst", "Acme", "a much longer and more useful description " * 5, "https://acme.se/1"
            ),
            ad("jobicy", "Pastry Chef", "Bakery", "bake"),
        ]
    )
    merged = process_job_dataframe(raw.copy())
    analyst = merged[merged["display_title"] == "Data Analyst"].iloc[0]
    assert len(merged) == 2
    assert "much longer" in analyst["description"]
    assert {o["apply_link"] for o in analyst["apply_options"]} == {"https://linkedin.com/jobs/1", "https://acme.se/1"}
    assert analyst["sources"] == ["jobtech", "serpapi"]

    summary = aggregate.coverage_summary(raw, merged)
    assert summary.startswith("2 after merging")
    assert "jobicy=1 (unique 1, described 0)" in summary and "serpapi=1 (unique 0, described 0)" in summary


def test_mixed_date_formats_from_different_sources_all_survive_the_date_filter(monkeypatch):
    today = pd.Timestamp.now(tz="UTC")
    formats = [
        today.strftime("%Y-%m-%d"),  # Bundesagentur
        today.strftime("%Y-%m-%dT%H:%M:%S"),  # JobTech (no time zone)
        today.strftime("%Y-%m-%dT%H:%M:%S+00:00"),  # Jobicy
        today.isoformat(),  # SerpApi (computed)
    ]
    jobs = [job(f"s{i}", f"Job {i}", "Co", "", "", d, []) for i, d in enumerate(formats)]
    monkeypatch.setattr(aggregate, "SOURCES", [fake_source("all", jobs)])
    df = asyncio.run(aggregate.fetch_jobs(["x"], COUNTRY, "", "week"))
    assert len(df) == 4


def test_same_title_at_different_companies_is_not_merged():
    raw = pd.DataFrame(
        [
            ad("jobtech", "Software Engineer", "IKEA IT AB"),
            ad("jobtech", "Software Engineer", "Saab AB"),
            ad("serpapi", "Software Engineer (m/f/d)", "IKEA"),
        ]
    )
    merged = process_job_dataframe(raw.copy())
    assert len(merged) == 2  # the two IKEA ads merge; Saab stays separate
    assert sorted(c.split()[0] for c in merged["display_company"]) == ["Ikea", "Saab"]
