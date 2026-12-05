from datetime import UTC, datetime, timedelta
from io import BytesIO

import pandas as pd
import pytest
from werkzeug.datastructures import FileStorage, MultiDict

from src.utils import (
    InputError,
    clean_url,
    detect_file_type,
    excerpt,
    extract_cv_text,
    extract_domain,
    is_blocked_publisher,
    parse_relative_date,
    preprocess_text,
    process_job_dataframe,
    split_terms,
    tidy_description,
    validate_and_clean_input,
)


def upload(data, filename):
    return FileStorage(stream=BytesIO(data), filename=filename)


def form(**overrides):
    values = {"search_terms": "Data Analyst", "country": "Switzerland,CH", "region": "", "posted_since": "week"}
    values.update(overrides)
    return MultiDict(values)


def test_preprocess_text_keeps_letters_of_any_script():
    assert preprocess_text("Hello World!! This is a test. 1_23") == "hello world this is a test 1 23"
    assert preprocess_text("Développeur·euse — Zürich") == "développeur euse zürich"
    assert preprocess_text(None) == ""


def test_split_terms_dedupes_and_drops_empty():
    assert split_terms("Software Developer, ;  python engineer;Software developer,,") == [
        "software developer",
        "python engineer",
    ]


@pytest.mark.parametrize(
    ("data", "expected"),
    [(b"%PDF-1.7 ...", "pdf"), (b"PK\x03\x04...", "docx"), (b"{\\rtf1 hello}", "rtf"), (b"plain text", "txt"),
     (b"\xff\xd8\xff\xe0 jpeg", None)],
)  # fmt: skip
def test_detect_file_type_uses_content_not_name(data, expected):
    assert detect_file_type(data) == expected


def test_extract_cv_text_from_pdf_docx_rtf_txt(pdf_bytes, docx_bytes):
    assert extract_cv_text(upload(pdf_bytes, "cv.pdf")) == "skilled python developer 123"
    assert "senior data analyst" in extract_cv_text(upload(docx_bytes, "cv.docx"))
    assert extract_cv_text(upload(b"{\\rtf1\\ansi Product manager}", "cv.rtf")) == "product manager"
    assert extract_cv_text(upload("Ingénieure logiciel".encode(), "cv.txt")) == "ingénieure logiciel"


def test_extract_cv_text_rejects_bad_files():
    with pytest.raises(InputError):
        extract_cv_text(upload(b"\xff\xd8\xff\xe0", "photo.jpg"))  # wrong extension
    with pytest.raises(InputError):
        extract_cv_text(upload(b"\xff\xd8\xff\xe0\x00\x10JFIF", "cv.pdf"))  # disguised image
    with pytest.raises(InputError):
        extract_cv_text(upload(b"PK\x03\x04 not really a docx", "cv.docx"))  # corrupt file
    with pytest.raises(InputError):
        extract_cv_text(upload(b"   ", "cv.txt"))  # empty


def test_validate_and_clean_input_happy_path(pdf_bytes):
    result = validate_and_clean_input(
        form(search_terms="Software Developer, Python Engineer", preferred_keywords="Machine-Learning"),
        {"cv_file": upload(pdf_bytes, "cv.pdf")},
    )
    assert result["search_terms"] == ["software developer", "python engineer"]
    assert result["country"] == {"name": "Switzerland", "code": "ch"}
    assert result["interval"] == "week"
    assert result["cv_text"] == "skilled python developer 123"
    assert "machine learning" in result["preferred_keywords"]
    assert result["preferred_keywords"].count("machine learning") == 2  # user keywords weigh double


def test_validate_without_cv_uses_keywords_as_profile():
    result = validate_and_clean_input(form(), {})
    assert set(result["cv_text"].split()) == {"data", "analyst"}


@pytest.mark.parametrize(
    "bad_form",
    [
        form(search_terms=""),
        form(search_terms="!@#$%"),
        form(search_terms="a, b, c, d, e, f"),  # too many paid searches
        form(country=""),
        form(country="Switzerland"),  # missing code used to crash with a 500
        form(country="Switzerland,<script>"),
        form(preferred_keywords="x" * 600),
    ],
)
def test_validate_rejects_invalid_forms(bad_form):
    with pytest.raises(InputError):
        validate_and_clean_input(bad_form, {})


def test_validate_normalises_unknown_interval():
    assert validate_and_clean_input(form(posted_since="forever"), {})["interval"] == "month"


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


def test_process_job_dataframe_merges_duplicates_and_drops_blocked_boards():
    jobs = pd.DataFrame(
        {
            "title": ["Data Analyst", "Data Analyst", "Chef", "Gardener"],
            "company": ["Acme AG", "Acme AG", "Bistro", "Greens"],
            "description": ["SQL dashboards", "SQL dashboards", "Cooking", "Plants"],
            "date_posted": [None, "", None, None],
            "apply_options": [
                [{"publisher": "LinkedIn", "apply_link": "https://www.linkedin.com/jobs/1?trk=x"}],
                [
                    {"publisher": "Indeed", "apply_link": "https://ch.indeed.com/viewjob?jk=1&from=x"},
                    {"publisher": "Bad", "apply_link": "javascript:alert(1)"},
                    {"publisher": "Broken", "apply_link": None},
                ],
                [{"publisher": "Jooble", "apply_link": "https://jooble.org/job/2"}],
                [{"publisher": "Greens", "apply_link": "https://greens.example/careers/3"}],
            ],
        }
    )
    out = process_job_dataframe(jobs)
    assert list(out["display_title"]) == ["Data Analyst", "Gardener"]  # duplicate merged, Jooble-only job dropped
    links = {o["apply_link"] for o in out.iloc[0]["apply_options"]}
    assert links == {"https://linkedin.com/jobs/1", "https://ch.indeed.com/viewjob?jk=1"}
    assert out.iloc[0]["description"].startswith("data analyst")


def test_process_job_dataframe_keeps_readable_description():
    jobs = pd.DataFrame(
        {
            "title": ["Data Analyst", "Chef"],
            "company": ["Acme", "Bistro"],
            "description": ["We use SQL & Python.\n\n\n\n  Apply   today!  ", None],
            "date_posted": [None, None],
            "apply_options": [
                [{"publisher": "Acme", "apply_link": "https://acme.example/jobs/1"}],
                [{"publisher": "Bistro", "apply_link": "https://bistro.example/jobs/2"}],
            ],
        }
    )
    out = process_job_dataframe(jobs)
    assert out.iloc[0]["display_description"] == "We use SQL & Python.\n\nApply today!"
    assert out.iloc[0]["description"] == "data analyst we use sql python apply today"
    assert out.iloc[1]["display_description"] == ""


def test_tidy_description_and_excerpt():
    assert tidy_description(None) == ""
    assert tidy_description(" a \u00a0 b \n\n\n\nc ") == "a b\n\nc"
    assert tidy_description("## Your tasks\n- Plan our **strategy**\n- C# and snake__case, __Apply now__") == (
        "Your tasks\n- Plan our strategy\n- C# and snake__case, Apply now"
    )
    assert excerpt("short", 10) == "short"
    assert excerpt(None, 10) == ""
    cut = excerpt("word " * 400, 1500)
    assert len(cut) <= 1501 and cut.endswith("word…")


def test_clean_url_keeps_job_ids_and_drops_tracking():
    assert clean_url("https://boards.greenhouse.io/acme/jobs?gh_jid=123&utm_source=google") == (
        "https://boards.greenhouse.io/acme/jobs?gh_jid=123"
    )
    assert clean_url("https://ch.linkedin.com/jobs/view/1?trk=abc#top") == "https://linkedin.com/jobs/view/1"


def test_publisher_helpers():
    assert extract_domain("https://www.jobs.co.uk/x") == "Jobs"
    assert extract_domain("https://careers.acme.com/x") == "Acme"
    assert is_blocked_publisher("https://ch.jooble.org/job/1")
    assert not is_blocked_publisher("https://lottery.example/jobs/1")  # 'otta' is blocked, but only as a whole label
