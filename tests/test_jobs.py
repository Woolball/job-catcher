from src.jobs import clean_url, extract_domain, is_blocked_publisher, process_jobs


def rows(columns):
    """Column lists -> one dict per job."""
    return [dict(zip(columns, values, strict=True)) for values in zip(*columns.values(), strict=True)]


def test_process_jobs_merges_duplicates_and_drops_blocked_boards():
    jobs = rows(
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
    out = process_jobs(jobs)
    assert [job["display_title"] for job in out] == [
        "Data Analyst",
        "Gardener",
    ]  # duplicate merged, Jooble-only job dropped
    links = {o["apply_link"] for o in out[0]["apply_options"]}
    assert links == {"https://linkedin.com/jobs/1", "https://ch.indeed.com/viewjob?jk=1"}
    assert out[0]["description"].startswith("data analyst")


def test_process_jobs_keeps_readable_description():
    jobs = rows(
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
    out = process_jobs(jobs)
    assert out[0]["display_description"] == "We use SQL & Python.\n\nApply today!"
    assert out[0]["description"] == "data analyst we use sql python apply today"
    assert out[1]["display_description"] == ""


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


def test_process_jobs_gives_the_page_a_short_place_and_the_exact_posting_time():
    jobs = rows(
        {
            "title": ["Data Analyst", "Chef"],
            "company": ["Acme", "Bistro"],
            "location": ["Zürich, ZH, Schweiz", None],
            "description": ["SQL", "Cooking"],
            "date_posted": ["2026-12-01T08:00:00+00:00", None],
            "apply_options": [
                [{"publisher": "Acme", "apply_link": "https://acme.example/jobs/1"}],
                [{"publisher": "Bistro", "apply_link": "https://bistro.example/jobs/2"}],
            ],
        }
    )
    by_title = {job["display_title"]: job for job in process_jobs(jobs)}
    assert by_title["Data Analyst"]["display_location"] == "Zürich"
    assert by_title["Data Analyst"]["posted_at"].startswith("2026-12-01T08:00")
    assert by_title["Chef"]["display_location"] == "" and by_title["Chef"]["posted_at"] is None
