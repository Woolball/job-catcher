"""Visit notes must tell how the site is used without being able to hold who used it or what they typed."""

import importlib.util
import logging
import re
from pathlib import Path

import pytest

import app as app_module
from src import visits

ROOT = Path(app_module.app.root_path)
PERSON = {"User-Agent": "Mozilla/5.0 (iPhone; CPU iPhone OS 18_7 like Mac OS X) Mobile/15E148 Safari/604.1"}
SECRET = "Zanzibar Quokka, zq@example.com"


@pytest.fixture
def client():
    app_module.limiter.reset()
    with app_module.app.test_client() as client:
        yield client


def notes(caplog):
    return [r.getMessage() for r in caplog.records if r.name == "src.visits"]


def test_a_note_becomes_one_log_line(client, caplog):
    caplog.set_level(logging.INFO)
    note = {"part": "first", "from": "google", "steps": "searched+results+opened", "cv": "yes", "opened_top": 2}
    assert client.post("/visit", json=note, headers=PERSON).status_code == 204
    (line,) = notes(caplog)
    expected = "Visit: part=first from=google steps=searched+results+opened cv=yes opened_top=2 on=phone"
    assert sorted(line.split()) == sorted(expected.split())


def test_anything_not_listed_is_left_out(client, caplog):
    caplog.set_level(logging.INFO)
    for name in (*visits.VALUES, *visits.COUNTS, SECRET):
        for value in (SECRET, f"google+{SECRET}", [SECRET], {SECRET: 1}, 41796543210, -1, True, None):
            client.post("/visit", json={"part": "first", name: value}, headers=PERSON)
        app_module.limiter.reset()
    for body in (SECRET, f'"{SECRET}"', f'["{SECRET}"]', "{", ""):
        assert client.post("/visit", data=body, headers=PERSON).status_code == 204
    lines = notes(caplog)
    assert lines and all(re.fullmatch(r"Visit: part=first on=phone ignored=1", line) for line in lines)


@pytest.mark.parametrize(
    "headers",
    [{**PERSON, "Sec-GPC": "1"}, {**PERSON, "DNT": "1"}, {"User-Agent": "Mozilla/5.0 (compatible; Googlebot/2.1)"},
     {"User-Agent": ""}],
)  # fmt: skip
def test_no_notes_for_bots_or_browsers_asking_not_to_be_tracked(client, caplog, headers):
    caplog.set_level(logging.INFO)
    assert b"data-came-from" not in client.get("/", headers=headers).data  # so the page sends nothing
    client.post("/visit", json={"part": "first"}, headers=headers)
    assert notes(caplog) == []


@pytest.mark.parametrize(
    ("link", "referrer", "expected"),
    [("/", "https://www.google.ch/search?q=secret", "google"), ("/", "https://gemini.google.com/app", "gemini"),
     ("/?utm_source=chatgpt.com", None, "chatgpt"), ("/?ref=Launchtory/", None, "launchtory"),
     ("/?ref=halabi.me", "https://halabi.me/", "halabi"), ("/", "android-app://com.linkedin.android/", "linkedin"),
     ("/", None, "direct"), ("/", "http://localhost/", "direct"), ("/", "https://secret.example/me", "other"),
     ("/?ref=%22%3E%3Cscript%3E", None, "other"), ("/", "http://[broken", "other")],
)  # fmt: skip
def test_only_the_kind_of_site_a_visitor_came_from_is_kept(client, link, referrer, expected):
    page = client.get(link, headers=PERSON | ({"Referer": referrer} if referrer else {})).get_data(as_text=True)
    assert re.search(r'data-came-from="([^"]*)"', page).group(1) == expected


def test_every_name_the_page_can_send_is_accepted(client):
    """A name missing from src/visits.py would silently never be counted."""
    page = client.get("/", headers=PERSON).get_data(as_text=True)
    main, visit = ((ROOT / "static/js" / name).read_text() for name in ("main.js", "visit.js"))
    sent = set(re.findall(r'data-visit="(.+?)"', page)) | set(re.findall(r"'(widen_\w+)'", main))
    sent |= {f"failed_{kind}" for kind in re.findall(r"failed: '(.+?)'", main)}
    sent |= set(re.findall(r"count\('(.+?)'\)", visit))
    assert len(sent) > 15 and sent <= visits.COUNTS
    assert set(re.findall(r"step\('(\w+)'\)", visit)) == visits.VALUES["steps"]


def test_notes_are_not_logged_next_to_the_senders_browser_details():
    spec = importlib.util.spec_from_file_location("gunicorn_conf", ROOT / "gunicorn.conf.py")
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)

    def logged(request):
        line = f'1.2.3.4 - - [date] "{request} HTTP/1.1" 200 0 "-" "Mozilla/5.0"'
        return conf._SkipQuietRequests().filter(logging.LogRecord("gunicorn.access", 20, "", 0, line, None, None))

    assert [logged(r) for r in ("GET /", "POST /search-jobs", "POST /visit", "GET /healthz")] == [
        True,
        True,
        False,
        False,
    ]


def ads(*titles_and_companies):
    return [
        {"title": title, "company": company, "description": f"{title} {SECRET} Python", "date_posted": None,
         "apply_options": [{"publisher": company, "apply_link": f"https://{company}.example/{i}"}]}
        for i, (title, company) in enumerate(titles_and_companies)
    ]  # fmt: skip


def search(client, monkeypatch, found, headers=PERSON, **form):
    async def fetch(*args):
        return found

    monkeypatch.setattr(app_module, "fetch_jobs", fetch)
    data = {"country": "Switzerland,CH", "region": "Zanzibar", "posted_since": "month", **form}
    assert client.post("/search-jobs", data=data, headers=headers).status_code == 200


def test_searched_words_are_noted_when_several_employers_use_them(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    found = ads(("Head Nurse", "acme"), ("Nurse", "bolt"), ("Night Nurse", "core"), ("Cook", "dune"))
    search(
        client, monkeypatch, found, search_terms="Nurse, Cook", preferred_keywords="python", exclude_keywords="night"
    )
    line = 'Searched: country=ch found=4 titles="nurse (3)" wanted="python (4)" unrecognised=2'
    assert notes(caplog) == [line]


def test_personal_text_in_a_search_is_never_noted(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    # Even when the ads of one employer contain it
    found = ads(*[(f"Nurse {SECRET} {kind}", "acme") for kind in ("day", "night", "summer", "winter")])
    personal = {"search_terms": SECRET, "preferred_keywords": SECRET, "exclude_keywords": "quokka"}
    search(client, monkeypatch, found, **personal)
    search(client, monkeypatch, [], **personal)
    assert len(notes(caplog)) == 2
    assert not re.search("quokka|zanzibar|zq|example", caplog.text, re.I)


def test_searches_are_not_noted_when_the_browser_asks_not_to_be_tracked(client, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    search(client, monkeypatch, ads(("Nurse", "acme")), headers={**PERSON, "Sec-GPC": "1"}, search_terms="Nurse")
    assert notes(caplog) == []
