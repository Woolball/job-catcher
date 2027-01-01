import importlib
import json
import re
from html import escape
from io import BytesIO

import pytest
import redis

import app as app_module
from config import Config
from src import cache
from src import faq as faq_module
from src.faq import FAQ
from src.fetchers import QuotaExceeded

MALICIOUS = '<img src=x onerror="alert(1)">'


def fake_jobs():
    return [
        {
            "title": "Data Analyst",
            "company": "Acme",
            "description": "Build SQL dashboards in Python.\nReporting to the CFO. " + "More details. " * 200,
            "date_posted": None,
            "apply_options": [{"publisher": "Acme", "apply_link": "https://acme.example/jobs/1"}],
        },
        {
            "title": MALICIOUS,
            "company": "Evil Corp",
            "description": MALICIOUS,
            "date_posted": None,
            "apply_options": [{"publisher": "Evil", "apply_link": "https://evil.example/jobs/2"}],
        },
    ]


@pytest.fixture
def client(monkeypatch):
    async def fetch(search_terms, country, location, interval):
        return fake_jobs()

    monkeypatch.setattr(app_module, "fetch_jobs", fetch)
    app_module.app.config["TESTING"] = True
    app_module.limiter.reset()
    with app_module.app.test_client() as client:
        yield client


FORM = {"search_terms": "Data Analyst", "country": "Switzerland,CH", "posted_since": "week"}


def test_home_page_has_security_headers(client):
    response = client.get("/", headers={"CF-IPCountry": "CH"})
    assert response.status_code == 200
    assert b'data-country-hint="CH"' in response.data
    csp = response.headers["Content-Security-Policy"]
    assert "unsafe-inline" not in csp.split("script-src")[1].split(";")[0]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "Strict-Transport-Security" in response.headers


def test_country_hint_is_sanitised(client):
    assert b'data-country-hint=""' in client.get("/", headers={"CF-IPCountry": '"><script>'}).data


def test_search_returns_ranked_jobs(client):
    response = client.post("/search-jobs", data=FORM)
    assert response.status_code == 200
    jobs = response.get_json()["jobs"]
    assert jobs[0]["display_title"] == "Data Analyst"
    assert {"display_title", "display_company", "date_posted", "tier", "apply_options"} <= set(jobs[0])


def test_search_with_cv_upload(client):
    data = {**FORM, "cv_file": (BytesIO(b"Data analyst skilled in SQL and dashboards"), "cv.txt")}
    response = client.post("/search-jobs", data=data, content_type="multipart/form-data")
    assert response.status_code == 200
    jobs = response.get_json()["jobs"]
    assert "sql dashboards" in jobs[0]["matched_terms"]  # "SQL and dashboards" minus the stopword
    assert all(len(job["matched_terms"]) <= 5 for job in jobs)


def test_search_returns_readable_description_excerpt(client):
    jobs = client.post("/search-jobs", data=FORM).get_json()["jobs"]
    by_title = {job["display_title"]: job for job in jobs}
    description = by_title["Data Analyst"]["display_description"]
    assert description.startswith("Build SQL dashboards in Python.\nReporting to the CFO.")
    assert len(description) <= 1501 and description.endswith("…")
    # Third-party text is sent as plain text; the page inserts it with textContent, never as HTML
    assert by_title[MALICIOUS]["display_description"] == MALICIOUS


def test_sitemap_lists_the_home_page(client):
    response = client.get("/sitemap.xml")
    assert response.status_code == 200
    assert response.mimetype == "application/xml"
    assert b"<loc>https://job-catcher.onrender.com/</loc>" in response.data
    assert b"Sitemap: https://job-catcher.onrender.com/sitemap.xml" in client.get("/robots.txt").data


def test_home_page_has_seo_tags(client):
    html = client.get("/").data
    assert b'<link rel="canonical" href="https://job-catcher.onrender.com/">' in html
    assert b'<meta name="description"' in html
    assert b'property="og:title"' in html and b'name="twitter:card"' in html
    assert b'content="https://job-catcher.onrender.com/static/social-card.png"' in html
    assert client.get("/static/social-card.png").status_code == 200


def test_structured_data_describes_the_app_and_repeats_the_visible_faq(client):
    html = client.get("/").get_data(as_text=True)
    block = re.search(r'<script type="application/ld\+json">(.*?)</script>', html, re.S).group(1)
    graph = {node["@type"]: node for node in json.loads(block)["@graph"]}
    assert {"WebSite", "WebApplication", "SoftwareSourceCode", "Person", "FAQPage"} <= set(graph)
    assert graph["WebApplication"]["offers"]["price"] == "0"
    questions = [q["name"] for q in graph["FAQPage"]["mainEntity"]]
    assert questions == [item["question"] for item in FAQ]
    assert all(escape(question) in html for question in questions)  # each one is also on the page


@pytest.mark.parametrize(("key", "named"), [("", False), ("a-key", True)])
def test_faq_names_the_jobs_api_only_when_it_is_used(monkeypatch, key, named):
    """Visitors are told where their search terms go."""
    with monkeypatch.context() as m:
        m.setattr(Config, "THEJOBSAPI_KEY", key)
        answers = {q["id"]: q["answer"] for q in importlib.reload(faq_module).FAQ}
    importlib.reload(faq_module)
    assert all(("The Jobs API" in answers[q]) is named for q in ("sources", "privacy"))


def test_llms_txt_summarises_the_site(client):
    response = client.get("/llms.txt")
    assert response.status_code == 200
    assert response.mimetype == "text/plain"
    assert response.get_data(as_text=True).startswith("# Job Catcher")


def test_invalid_file_is_rejected(client):
    data = {**FORM, "cv_file": (BytesIO(b"\xff\xd8\xff\xe0"), "photo.jpg")}
    response = client.post("/search-jobs", data=data, content_type="multipart/form-data")
    assert response.status_code == 400
    assert "Unsupported" in response.get_json()["error"]


def test_bad_form_returns_400_not_500(client):
    assert client.post("/search-jobs", data={**FORM, "country": "Nowhere"}).status_code == 400


def test_honeypot_blocks_bots(client):
    assert client.post("/search-jobs", data={**FORM, "jamesbond": "007"}).status_code == 400


def test_excluding_every_job_says_so(client):
    response = client.post("/search-jobs", data={**FORM, "exclude_keywords": "sql, img"})
    assert response.status_code == 200
    assert response.get_json()["jobs"] == [] and "excluded keywords" in response.get_json()["message"]


def test_quota_exceeded_returns_503(client, monkeypatch):
    async def fetch(*args):
        raise QuotaExceeded()

    monkeypatch.setattr(app_module, "fetch_jobs", fetch)
    assert client.post("/search-jobs", data=FORM).status_code == 503


def test_rate_limit(client, monkeypatch):
    statuses = [client.post("/search-jobs", data=FORM).status_code for _ in range(11)]
    assert statuses[-1] == 429


def test_healthz(client):
    assert client.get("/healthz").get_json() == {"status": "healthy"}


def test_cache_roundtrip():
    cache.set_json("test:key", [{"a": 1}], ttl=60)
    assert cache.get_json("test:key") == [{"a": 1}]
    assert cache.get_json("test:missing") is None


def test_redis_is_used_when_configured_and_its_failure_is_survived(monkeypatch):
    """The live site runs on Redis, the other tests on memory."""
    stored = {}

    class FakeRedis:
        get = staticmethod(stored.get)
        expire = staticmethod(lambda key, ttl: None)

        @staticmethod
        def setex(key, ttl, value):
            stored[key] = value

        @staticmethod
        def incrby(key, amount):
            stored[key] = stored.get(key, 0) + amount
            return stored[key]

    def fail(*args):
        raise redis.RedisError("down")

    monkeypatch.setattr(cache, "_memory", {})
    monkeypatch.setattr(cache, "_redis_client", FakeRedis)
    cache.set_json("key", [{"a": 1}])
    assert cache.get_json("key") == [{"a": 1}] and cache.get_json("missing") is None
    assert [cache.increment_daily("calls", 2), cache.increment_daily("calls")] == [2, 3]
    assert len(stored) == 2 and cache._memory == {}

    for name in ("get", "setex", "incrby"):
        monkeypatch.setattr(FakeRedis, name, fail)
    cache.set_json("key", [])
    assert cache.get_json("key") is None and cache.increment_daily("calls") == 1


def test_home_page_lists_the_countries_with_local_jobs(client):
    page = client.get("/").get_data(as_text=True)
    assert 'data-local-countries="' in page and ",se," in page
