from io import BytesIO

import pytest
from werkzeug.datastructures import FileStorage, MultiDict

from src.errors import InputError
from src.forms import validate_and_clean_input


def upload(data, filename):
    return FileStorage(stream=BytesIO(data), filename=filename)


def form(**overrides):
    values = {"search_terms": "Data Analyst", "country": "Switzerland,CH", "region": "", "posted_since": "week"}
    values.update(overrides)
    return MultiDict(values)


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
