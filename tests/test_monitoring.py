"""Error reports must help fix crashes without carrying visitors' data or API keys."""

import logging
from io import BytesIO

import pytest
import sentry_sdk
from sentry_sdk.transport import Transport

import app as app_module
from config import Config
from src import monitoring

CV_MARKER = "Zanzibarcvsecretmarker"
FORM_MARKER = "Quokkasearchmarker"
API_KEY = "sk-test-0123456789abcdef"


class CapturingTransport(Transport):
    def __init__(self, options=None):
        super().__init__(options)
        self.envelopes = []

    def capture_envelope(self, envelope):
        self.envelopes.append(envelope.serialize().decode("utf-8", "replace"))


@pytest.fixture
def reports(monkeypatch):
    transport = CapturingTransport()
    real_init = sentry_sdk.init
    monkeypatch.setattr(Config, "SENTRY_DSN", "https://public@o0.ingest.sentry.io/0")
    monkeypatch.setattr(Config, "SERP_API_KEY", API_KEY)
    monkeypatch.setattr(sentry_sdk, "init", lambda **kw: real_init(transport=transport, **kw))
    assert monitoring.init_error_reports()
    yield transport
    sentry_sdk.get_client().close()
    sentry_sdk.init()  # back to a disabled client for the other tests


def test_a_failed_search_is_reported_without_cv_form_text_or_keys(reports, monkeypatch, caplog):
    caplog.set_level(logging.INFO)  # as on the live site: reports carry the log lines that led to the error

    async def failing_fetch(search_terms, country, location, interval):
        try:
            raise ConnectionError(f"GET https://serpapi.com/search.json?api_key={API_KEY}&q=x failed")
        except ConnectionError as e:
            raise RuntimeError("source failed") from e

    monkeypatch.setattr(app_module, "fetch_jobs", failing_fetch)
    app_module.app.config["TESTING"] = True
    app_module.limiter.reset()
    with app_module.app.test_client() as client:
        client.post("/visit", json={"part": "first", "from": "ecosia"}, headers={"User-Agent": "Mozilla/5.0"})
        response = client.post(
            "/search-jobs",
            data={
                "search_terms": f"data analyst {FORM_MARKER}",
                "country": "Germany,de",
                "cv_file": (BytesIO(f"Experienced analyst {CV_MARKER} with SQL.".encode()), "cv.txt"),
            },
            content_type="multipart/form-data",
        )
    assert response.status_code == 500
    sentry_sdk.flush()

    sent = "\n".join(reports.envelopes)
    assert "source failed" in sent  # the error itself is reported
    assert CV_MARKER not in sent
    assert FORM_MARKER not in sent
    assert API_KEY not in sent
    assert "Search: 1 term" in sent
    assert "Visit:" not in sent  # usage notes stay in the server log


def test_reports_are_off_without_a_dsn(monkeypatch):
    monkeypatch.setattr(Config, "SENTRY_DSN", "")
    assert monitoring.init_error_reports() is False


def test_scrub_removes_key_values_anywhere():
    event = {"exception": {"values": [{"value": f"url?app_key={API_KEY}"}]}, "extra": {"k": [API_KEY]}}
    original = Config.SERP_API_KEY
    Config.SERP_API_KEY = API_KEY
    try:
        cleaned = monitoring.scrub(event)
    finally:
        Config.SERP_API_KEY = original
    assert API_KEY not in str(cleaned)


def test_scrub_removes_the_jobs_api_key(monkeypatch):
    monkeypatch.setattr(Config, "SERP_API_KEY", "")
    monkeypatch.setattr(Config, "THEJOBSAPI_KEY", API_KEY)
    event = {"exception": {"values": [{"value": f"Authorization: Bearer {API_KEY}"}]}}
    assert API_KEY not in str(monitoring.scrub(event))
