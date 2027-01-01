import io
import os
import sys

import pytest

# Test settings must be in place before the app modules are imported.
os.environ.update(
    {
        "SOURCES": "serpapi,jobtech,bundesagentur,jobicy",
        "SERP_API_KEY": "test-key",
        "REDIS_HOST": "",
        "SENTRY_DSN": "",  # never report test errors, whatever .env says
        "SERPAPI_DAILY_CALL_LIMIT": "1000",
    }
)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

MINIMAL_PDF = b"""%PDF-1.4
1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj
2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj
3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj
4 0 obj << /Length 58 >> stream
BT /F1 18 Tf 72 720 Td (Skilled Python developer 123) Tj ET
endstream endobj
5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj
trailer << /Root 1 0 R >>
%%EOF
"""


@pytest.fixture
def pdf_bytes():
    return MINIMAL_PDF


@pytest.fixture
def docx_bytes():
    import docx

    document = docx.Document()
    document.add_paragraph("Senior data analyst with SQL and Python experience")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()
