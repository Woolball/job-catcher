# Gunicorn reads this file automatically when started from the project root.
# Sized for Render Starter (512 MB, 0.5 CPU). Load-tested on x86 (as Render runs) at 512 MB: idle ~170 MB, one
# search with a PDF CV peaks ~215 MB, 4 simultaneous 5-title searches ~265 MB. Needs MALLOC_ARENA_MAX=2 in the
# environment, which stops memory creeping up search after search.
import logging
import os

workers = 1  # one copy of the AI model in memory
threads = int(os.getenv("GUNICORN_THREADS", "4"))  # searches in parallel; their rankings run one at a time
timeout = 120  # a 5-title search takes ~20 s on 0.5 CPU, longer when it waits for others
graceful_timeout = 30
accesslog = "-"


class _SkipQuietRequests(logging.Filter):
    """Kept out of the access log: /healthz, called by Render every few seconds, and /visit, whose anonymous notes
    (src/visits.py) must not be logged next to the sender's browser details."""

    def filter(self, record):
        return not any(path in record.getMessage() for path in ("/healthz", "POST /visit "))


def on_starting(server):
    logging.getLogger("gunicorn.access").addFilter(_SkipQuietRequests())
