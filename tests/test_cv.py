from io import BytesIO

import pytest
from werkzeug.datastructures import FileStorage

from src.cv import detect_file_type, extract_cv_text
from src.errors import InputError


def upload(data, filename):
    return FileStorage(stream=BytesIO(data), filename=filename)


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
