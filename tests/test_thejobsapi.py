"""The Jobs API source, offline. Requests and jobs returned are both paid for, so the tests count them."""

import asyncio

import aiohttp
import pytest

from config import Config
from src import cache
from src.fetchers import aggregate, http, thejobsapi
from src.jobs import process_jobs

KEY = "test-key-not-real-0123456789"
CANADA = {"name": "Canada", "code": "ca"}
UK = {"name": "United Kingdom", "code": "gb"}


class Answer:
    def __init__(self, status=200, body=None, retry_after=None):
        self.status, self.body = status, body
        self.headers = {} if retry_after is None else {"Retry-After": retry_after}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self, content_type=None):
        if self.body is None:
            raise ValueError("not JSON")
        return self.body


class Session:
    """Serves the given answers in order and records the requests."""

    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def get(self, url, params=None, headers=None):
        self.calls.append({"url": url, "params": dict(params), "headers": dict(headers)})
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def sent(self, name):
        return [call["params"].get(name) for call in self.calls]


def page(size, cursor=None, first_id=1):
    jobs = [
        {"id": n, "title": f"Data Analyst {n}", "organization": "Harbourline", "url": f"https://h.example/{n}"}
        for n in range(first_id, first_id + size)
    ]
    return Answer(body={"jobs": jobs, "next_cursor": cursor})


def problem(status, retry_after=None, **extra):
    # The API's error format; its detail can quote the search
    return Answer(status, {"status": status, "detail": 'Nothing for "data analyst"', **extra}, retry_after)


def search(session, term="data analyst", country=CANADA, region=""):
    return asyncio.run(thejobsapi.search(session, term, country, region))


def used():
    """(requests, jobs) counted against today's budgets."""
    return cache.increment_daily("thejobsapi_calls", 0), cache.increment_daily("thejobsapi_jobs", 0)


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    cache._memory.clear()
    monkeypatch.setattr(Config, "THEJOBSAPI_KEY", KEY)
    monkeypatch.setattr(Config, "THEJOBSAPI_COUNTRIES", set(thejobsapi.COUNTRIES))


@pytest.fixture
def waits(monkeypatch):
    slept = []

    async def fake_sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(thejobsapi.asyncio, "sleep", fake_sleep)
    return slept


def test_needs_a_key_and_covers_59_countries(monkeypatch):
    assert all(thejobsapi.supports({"name": "", "code": code}) for code in ("us", "ca", "gb", "au", "de", "ch"))
    assert len(thejobsapi.COUNTRIES) == 59
    assert not thejobsapi.supports({"name": "", "code": "zz"})

    monkeypatch.setattr(Config, "THEJOBSAPI_KEY", "")
    monkeypatch.setattr(thejobsapi, "_get", lambda *args: pytest.fail("no request should be made"))
    assert not thejobsapi.supports(CANADA)
    assert asyncio.run(aggregate.fetch_all(["data analyst"], CANADA, "", [thejobsapi])) == []


def test_only_the_countries_of_the_plan_are_asked_for(monkeypatch):
    """A country outside the plan is refused, which would use up the daily budget and promise local jobs in the form."""
    monkeypatch.setattr(Config, "THEJOBSAPI_COUNTRIES", {"us", "ca"})
    monkeypatch.setattr(thejobsapi, "_get", lambda *args: pytest.fail("no request should be made"))
    switzerland = {"name": "Switzerland", "code": "ch"}
    assert asyncio.run(aggregate.fetch_all(["nurse"], switzerland, "", [thejobsapi])) == [] and used() == (0, 0)
    assert aggregate.local_countries([thejobsapi]) == ["ca", "us"]


def test_quoted_title_and_sparse_remote_job():
    raw = {
        "title": "Data Analyst (Remote)",
        "remote": True,
        "first_seen_at": "2026-12-20T09:12:03Z",
        "url": "https://example.org/job",
    }
    session = Session(Answer(body={"jobs": [raw]}))
    (sparse,) = search(session, term='data "analyst')

    (call,) = session.calls
    assert call["url"] == "https://api.thejobsapi.com/v1/jobs"
    assert call["params"] == {
        "country": "CA",
        "title": '"data  analyst"',  # a phrase, whatever was typed
        "window": "30d",
        "description": "text",
        "limit": 50,
    }
    assert call["headers"]["Authorization"] == f"Bearer {KEY}"  # the only place the key goes

    assert sparse["title"] == "Data Analyst (Remote)" and sparse["company"] == "" and sparse["description"] == ""
    assert sparse["location"] == "Remote"
    assert sparse["date_posted"] == "2026-12-20T09:12:03+00:00"  # no employer date: the day it was first seen
    assert len(sparse["apply_options"]) == 1


def test_follows_the_cursor_through_a_short_page_and_an_empty_one():
    session = Session(page(20, cursor="a"), page(0, cursor="b"), page(5, first_id=20))  # job 20 comes twice
    assert len(search(session)) == 24
    assert session.sent("cursor") == [None, "a", "b"]
    assert session.sent("limit") == [50, 30, 30]  # never more than the jobs still wanted
    assert used() == (3, 25)


def test_stops_at_50_jobs_or_3_requests_even_with_a_cursor():
    session = Session(page(50, cursor="more"), page(50, first_id=51))
    assert len(search(session)) == 50 and len(session.calls) == 1

    session = Session(page(0, cursor="a"), page(0, cursor="b"), page(0, cursor="c"), page(9))
    assert search(session, term="nurse") == [] and len(session.calls) == 3
    assert used() == (4, 50)


@pytest.mark.parametrize(("code", "name"), [("ca", "province"), ("us", "state"), ("de", "region"), ("fr", "region")])
def test_a_region_is_asked_by_name_then_as_a_town_and_the_answer_is_remembered(code, name):
    country = {"name": "", "code": code}
    session = Session(problem(400), page(2), page(2))
    assert len(search(session, country=country, region="Springfield")) == 2
    search(session, term="nurse", country=country, region="Springfield")
    assert session.sent(name) == ["Springfield", None, None]
    assert session.sent("city") == [None, "Springfield", "Springfield"]


def test_a_uk_county_is_tried_as_a_town_once():
    session = Session(problem(400))
    with pytest.raises(http.SourceError, match="HTTP 400"):
        search(session, country=UK, region="Kent")
    assert session.sent("city") == ["Kent"] and session.sent("region") == [None]
    assert used() == (1, 0)


@pytest.mark.parametrize(("code", "city"), [("CH", "Zurich"), ("AE", "Dubai"), ("IN", "Mumbai"), ("SE", "Lund")])
def test_added_markets_use_city_directly(code, city):
    session = Session(page(1))
    country = {"code": code.lower()}
    assert thejobsapi.supports(country)
    assert len(search(session, country=country, region=city)) == 1
    assert session.sent("country") == [code]
    assert session.sent("city") == [city]
    assert session.sent("region") == [None]


def test_bad_title_does_not_hide_later_jobs_in_ontario():
    session = Session(problem(400), problem(400), page(1))
    with pytest.raises(http.SourceError):
        search(session, term="!!!", region="Ontario")
    assert len(search(session, term="nurse", region="Ontario")) == 1
    assert session.sent("province") == ["Ontario", None, "Ontario"]
    assert used() == (3, 1)


def test_ignore_old_negative_place_cache():
    cache.set_json(thejobsapi._place_key("ca", "Ontario"), "")
    assert len(search(Session(page(1)), term="nurse", region="Ontario")) == 1


@pytest.mark.parametrize(
    ("answer", "message"),
    [
        (problem(401), "HTTP 401 .* key was not accepted .*https://thejobsapi.com/dashboard/keys"),
        (problem(402), "HTTP 402 .* trial has ended .*https://thejobsapi.com/pricing"),
        (problem(403), "HTTP 403 .* not in the plan"),
        (problem(400), "HTTP 400 .* parameter was refused"),
        (problem(429, quota_exceeded="job"), "HTTP 429 .* job allowance is used up"),
        (problem(429, retry_after="120"), "HTTP 429 .* too many requests"),
        (problem(429, retry_after="-1"), "HTTP 429 .* too many requests"),
        (Answer(504, None), "HTTP 504 .* unavailable"),
        (Answer(200, {"jobs": "soon"}), "unreadable answer"),
    ],
)
def test_a_refused_search_costs_one_request_and_says_why(answer, message, waits):
    session = Session(answer)
    with pytest.raises(http.SourceError, match=message) as error:
        search(session)
    assert used() == (1, 0) and waits == []  # a used-up allowance or a long wait is not retried
    assert KEY not in str(error.value) and "data analyst" not in str(error.value)


def test_a_rate_limit_or_a_brief_outage_is_retried_once_after_the_wait_asked_for(waits):
    for n, first in enumerate((problem(429, retry_after="2"), problem(429), Answer(503, None, "soon"))):
        assert len(search(Session(first, page(4)), term=f"nurse {n}")) == 4
    assert waits == [2.0, 1.0, 1.0]  # one second when the header is missing or unreadable

    session = Session(problem(429), problem(429), page(4))
    with pytest.raises(http.SourceError, match="too many requests"):
        search(session)
    assert len(session.calls) == 2


@pytest.mark.parametrize(
    "failure",
    [
        TimeoutError(),
        aiohttp.ClientConnectionError(f"https://api.example/v1/jobs?title=data+analyst&key={KEY}"),
        ValueError(f"Newline or carriage return detected in headers: Bearer {KEY}"),
    ],
)
def test_timeouts_and_connection_errors_name_only_the_error_type(failure):
    with pytest.raises(http.SourceError) as error:
        search(Session(failure))
    assert str(error.value) == f"https://api.thejobsapi.com/v1/jobs: {type(failure).__name__}"
    assert used() == (1, 0)  # the jobs set aside for the request go back to the budget


def test_an_error_on_a_later_page_keeps_the_jobs_already_paid_for(caplog):
    session = Session(page(10, cursor="a"), problem(429, quota_exceeded="request"))
    assert len(search(session)) == 10
    assert "request allowance is used up" in caplog.text and used() == (2, 10)


def test_daily_budgets_shrink_the_last_page_then_stop_the_source(monkeypatch, caplog):
    monkeypatch.setattr(Config, "THEJOBSAPI_DAILY_JOB_LIMIT", 60)
    session = Session(page(50), page(10, first_id=51))
    assert len(search(session)) == 50 and len(search(session, term="nurse")) == 10
    assert session.sent("limit") == [50, 10]
    assert search(session, term="welder") == [] and used() == (2, 60)  # used up: nothing is asked
    assert "today's budget is used up" in caplog.text

    cache._memory.clear()
    monkeypatch.setattr(Config, "THEJOBSAPI_DAILY_CALL_LIMIT", 1)
    session = Session(page(5, cursor="a"), page(5, first_id=6))
    assert len(search(session)) == 5 and used() == (1, 5)  # page 2 would be a second request


def test_odd_records_and_empty_titles_lose_nothing_else():
    good = {"id": 7, "title": "Data Analyst", "organization": "Harbourline", "url": "https://h.example/7"}
    odd = [
        "not a job",
        {"id": [1], "title": 7, "organization": {"name": "Harbourline"}, "locations": "Toronto", "url": 5},
        {
            "id": {"a": 1},
            "description_text": ["x"],
            "posted_at": 12,
            "locations": [9, {"label": 3}, {"label": "Leeds"}],
        },
    ]
    jobs = search(Session(Answer(body={"jobs": [*odd, good], "next_cursor": None})))
    assert len(jobs) == 3 and jobs[1]["location"] == "Leeds" and jobs[1]["date_posted"] is None
    assert all(isinstance(j[k], str) for j in jobs for k in ("title", "company", "location", "description"))
    assert [m["display_title"] for m in process_jobs(jobs)] == ["Data Analyst"]  # the others have no link to show

    session = Session()
    assert search(session, term=' " ') == [] and session.calls == []


def test_a_failing_search_is_skipped_and_logged_without_the_key_or_the_search(monkeypatch, caplog):
    class OneSession(Session):
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(aiohttp, "ClientSession", lambda **kwargs: OneSession(problem(401)))
    assert asyncio.run(aggregate.fetch_all(["data analyst"], CANADA, "", [thejobsapi])) == []
    assert "Source thejobsapi failed" in caplog.text and "HTTP 401" in caplog.text
    assert KEY not in caplog.text and "data analyst" not in caplog.text
