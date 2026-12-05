"""Reading the uploaded CV, entirely in memory: nothing is written to disk."""

import io
import logging

import docx
import pdfplumber
from striprtf.striprtf import rtf_to_text
from werkzeug.datastructures import FileStorage

from config import Config

from .errors import InputError
from .text import preprocess_text

logger = logging.getLogger(__name__)


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def detect_file_type(data: bytes) -> str | None:
    """Identify the document type from its first bytes, ignoring the (untrusted) filename and browser MIME type."""
    if data.startswith(b"%PDF"):
        return "pdf"
    if data.startswith(b"PK\x03\x04"):
        return "docx"  # a ZIP container; python-docx validates that it really is a Word document
    if data.lstrip(b"\xef\xbb\xbf \r\n\t").startswith(b"{\\rtf"):
        return "rtf"
    try:
        data[:4096].decode("utf-8")
        return "txt"
    except UnicodeDecodeError:
        return None


def extract_text_from_pdf(data: bytes) -> str:
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        return " ".join(text for page in pdf.pages if (text := page.extract_text()))


def extract_text_from_docx(data: bytes) -> str:
    return " ".join(paragraph.text for paragraph in docx.Document(io.BytesIO(data)).paragraphs)


def extract_text_from_rtf(data: bytes) -> str:
    return rtf_to_text(data.decode("utf-8", errors="replace"))


def extract_text_from_txt(data: bytes) -> str:
    return data.decode("utf-8", errors="replace")


EXTRACTORS = {
    "pdf": extract_text_from_pdf,
    "docx": extract_text_from_docx,
    "rtf": extract_text_from_rtf,
    "txt": extract_text_from_txt,
}


def extract_cv_text(file_storage: FileStorage) -> str:
    """Return preprocessed CV text from an uploaded file, or raise InputError."""
    if not allowed_file(file_storage.filename or ""):
        raise InputError("Unsupported CV file type. Please upload a .pdf, .docx, .rtf or .txt file.")

    data = file_storage.read()
    file_type = detect_file_type(data)
    if file_type is None:
        raise InputError("Unsupported CV file type. Please upload a .pdf, .docx, .rtf or .txt file.")

    try:
        raw_text = EXTRACTORS[file_type](data)
    except Exception:
        logger.warning("Could not read uploaded CV (type=%s)", file_type, exc_info=True)
        raise InputError("We couldn't read that CV file. Please try another format.") from None

    cv_text = " ".join(preprocess_text(raw_text).split()[: Config.CV_TEXT_LIMIT])
    if not cv_text:
        raise InputError("The CV file appears to be empty or unreadable.")
    return cv_text
