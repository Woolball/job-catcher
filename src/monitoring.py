"""Error reports to Sentry (https://sentry.io), switched on by the SENTRY_DSN setting.

Only what is needed to fix a crash is sent: the error, the code path and the app's own log lines. Never sent:
CVs, form text, request bodies, headers, cookies, visitor IPs, variable values, or the job sources' API keys.
"""

import json
import logging
import os

from config import Config

logger = logging.getLogger(__name__)
REDACTED = "[redacted]"


def _secrets():
    keys = (Config.SERP_API_KEY, Config.ADZUNA_APP_ID, Config.ADZUNA_APP_KEY, Config.THEJOBSAPI_KEY)
    return [s for s in keys if s and len(s) >= 6]


def scrub(event, hint=None):
    """Last line of defence: remove any API key value wherever it appears in the report."""
    secrets = _secrets()
    if not secrets:
        return event
    text = json.dumps(event, default=str)
    if not any(s in text for s in secrets):
        return event
    for secret in secrets:
        text = text.replace(secret, REDACTED)
    return json.loads(text)


def drop_http_breadcrumbs(crumb, hint=None):
    """Outgoing calls to job sources carry API keys in their URLs: keep them out of reports."""
    return None if crumb.get("category") in ("httplib", "http", "aiohttp", "httpx") else scrub(crumb)


def init_error_reports():
    if not Config.SENTRY_DSN:
        return False
    import sentry_sdk
    from sentry_sdk.integrations.flask import FlaskIntegration
    from sentry_sdk.integrations.logging import LoggingIntegration, ignore_logger

    ignore_logger("src.visits")  # visit notes stay in the server log

    sentry_sdk.init(
        dsn=Config.SENTRY_DSN,
        # The app handles its errors and logs them: each ERROR log line becomes a report (INFO lines give context)
        integrations=[FlaskIntegration(), LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)],
        auto_enabling_integrations=False,  # no HTTP-client or Redis integrations (their URLs and keys stay out)
        data_collection={
            "user_info": False,
            "cookies": {"mode": "off"},
            "http_headers": {"request": {"mode": "off"}},
            "http_bodies": [],  # never the form or the uploaded CV
            "url_query_params": {"mode": "off"},
            "stack_frame_variables": False,  # variable values could hold CV text
        },
        before_send=scrub,
        before_breadcrumb=drop_http_breadcrumbs,
        traces_sample_rate=None,  # errors only, no performance tracing
        auto_session_tracking=False,
        environment=os.getenv("SENTRY_ENVIRONMENT", "production"),
        release=os.getenv("RENDER_GIT_COMMIT") or None,  # set by Render on each deploy
    )
    logger.info("Error reports: Sentry on")
    return True
