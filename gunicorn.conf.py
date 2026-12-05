# Gunicorn reads this file automatically when started from the project root.
import logging

workers = 1  # one copy of the AI model in memory
threads = 4
timeout = 120  # a search can take 20-40 s on a small instance
graceful_timeout = 30
accesslog = "-"


class _SkipHealthChecks(logging.Filter):
    """Render calls /healthz every few seconds; keep those out of the access log."""

    def filter(self, record):
        return "/healthz" not in record.getMessage()


def on_starting(server):
    logging.getLogger("gunicorn.access").addFilter(_SkipHealthChecks())
