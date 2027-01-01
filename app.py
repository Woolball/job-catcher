import asyncio
import ctypes
import ctypes.util
import gc
import logging
import os
import time
from xml.sax.saxutils import escape

from flask import Flask, Response, jsonify, render_template, request, send_from_directory
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from src import visits
from src.errors import InputError
from src.explain import matched_terms
from src.faq import FAQ
from src.fetchers import QuotaExceeded
from src.fetchers.aggregate import SOURCES, attributions, coverage_summary, fetch_jobs, local_countries
from src.forms import validate_and_clean_input
from src.jobs import dump_ranked_jobs, process_jobs
from src.monitoring import init_error_reports
from src.ranking import cpu_summary, get_embedder, rank_job_descriptions
from src.seo import DESCRIPTION, structured_data
from src.text import excerpt

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

# Public address of the site, used in the canonical link, social-sharing tags and the sitemap
SITE_URL = os.environ.get("SITE_URL", "https://job-catcher.onrender.com").rstrip("/")
DESCRIPTION_CHARS = 1500  # how much of each ad is sent to the page
STRUCTURED_DATA = structured_data(SITE_URL)  # the same on every visit: built once

# Memory allocator settings (glibc, i.e. Linux), applied before the model loads
_libc = ctypes.CDLL(ctypes.util.find_library("c")) if os.name == "posix" else None
_malloc_trim = getattr(_libc, "malloc_trim", None)
_mallopt = getattr(_libc, "mallopt", None)
if _mallopt:
    # glibc gives each big block (over 128 KB) its own memory, returned to the system as soon as it is freed,
    # but every such free raises that size limit (up to 32 MB), so the model's working buffers soon land in the
    # shared heap instead, which fragments and grows. Keeping the limit at 128 KB lowered the peak of a search
    # by 40-60 MB in the x86 test.
    _mallopt(-3, 128 * 1024)  # -3 = M_MMAP_THRESHOLD

Config.validate()
init_error_reports()
logger.info("Job sources: %s", ", ".join(s.NAME for s in SOURCES))
LOCAL_COUNTRIES = ",".join(local_countries())  # elsewhere only remote jobs can be found: the form says so
get_embedder()  # load the model at startup, not during the first search
logger.info("Embedding model: %s; CPU: %s", Config.EMBEDDING_MODEL, cpu_summary())

app = Flask(__name__, template_folder=Config.TEMPLATE_FOLDER, static_folder=Config.STATIC_FOLDER)
app.config.from_object(Config)
# Render terminates TLS in front of the app; trust its X-Forwarded-For/Proto so we see the real client IP.
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1)


def client_ip():
    """Visitor IP: Cloudflare (in front of Render) passes it in CF-Connecting-IP."""
    return request.headers.get("CF-Connecting-IP") or get_remote_address()


limiter = Limiter(
    client_ip,
    app=app,
    default_limits=["120 per minute"],
    storage_uri=Config.redis_url() or "memory://",
)


CSP = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' https://cdn.jsdelivr.net",
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net",
        "img-src 'self' data: https://icons.duckduckgo.com",
        "font-src 'self' https://cdn.jsdelivr.net",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    ]
)


@app.after_request
def add_security_headers(response):
    response.headers["Content-Security-Policy"] = CSP
    response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=(), interest-cohort=()"
    return response


@app.route("/", methods=["GET"])
def index():
    # Cloudflare (in front of Render) may tell us the visitor's country; used only to pre-select the form.
    country_hint = request.headers.get("CF-IPCountry", "").upper()
    if not (len(country_hint) == 2 and country_hint.isalpha()) or country_hint in ("XX", "T1"):
        country_hint = ""
    return render_template(
        "home.html",
        country_hint=country_hint,
        came_from=visits.came_from(request.args, request.referrer, request.host)
        if visits.welcome(request.headers)
        else None,
        local_countries=LOCAL_COUNTRIES,
        site_url=SITE_URL,
        description=DESCRIPTION,
        faq=FAQ,
        structured_data=STRUCTURED_DATA,
    )


@app.route("/visit", methods=["POST"])
@limiter.limit("30 per minute")
def visit_note():
    """What happened during a visit, without who or what was typed (src/visits.py)."""
    visits.record(request.get_json(force=True, silent=True), request.headers)
    return "", 204


def json_error(message, status):
    return jsonify({"error": message}), status


@app.route("/search-jobs", methods=["POST"])
@limiter.limit(Config.SEARCH_RATE_LIMIT)
def search_jobs():
    if request.form.get("jamesbond"):  # honeypot field: hidden from humans, filled in by bots
        logger.warning("Honeypot triggered")
        return json_error("Something fishy is going on!", 400)

    try:
        form_input = validate_and_clean_input(request.form, request.files)
    except InputError as e:
        return json_error(str(e), e.status)

    logger.info(
        "Search: %s term(s), country=%s, region=%s, since=%s, cv=%s",
        len(form_input["search_terms"]),
        form_input["country"]["code"],
        "yes" if form_input["region"] else "no",
        form_input["interval"],
        "yes" if request.files.get("cv_file") else "no",
    )

    try:
        started = time.monotonic()
        jobs = asyncio.run(
            fetch_jobs(form_input["search_terms"], form_input["country"], form_input["region"], form_input["interval"])
        )
        if not jobs:
            visits.record_search(form_input, [], request.headers)
            return jsonify({"jobs": [], "message": "No jobs found 😔. Try other job titles or a wider location."})

        fetched = time.monotonic()
        merged = process_jobs(jobs)
        visits.record_search(form_input, merged, request.headers)
        logger.info("Coverage: %s", coverage_summary(jobs, merged))
        del jobs  # the raw ads aren't needed any more: free them before the memory-hungry ranking
        ranked = rank_job_descriptions(
            merged,
            form_input["cv_text"],
            form_input["preferred_keywords"],
            form_input["required_keywords"],
            form_input["exclude_keywords"],
            max_jobs=Config.MAX_JOBS_TO_RANK,
            search_terms=form_input["search_terms"],
        )
        logger.info("Timing: fetch %.1fs, merge and rank %.1fs", fetched - started, time.monotonic() - fetched)
        if not ranked:
            return jsonify({"jobs": [], "message": "No jobs left after hiding the ones with your excluded keywords."})
        if Config.DUMP_RESULTS:
            dump_ranked_jobs(ranked, Config.DUMP_FILE_NAME)

        top = ranked[: Config.RESULTS_WANTED]
        terms = matched_terms(form_input["cv_text"], [job["description"] for job in top])
        country = form_input["country"]
        results = [
            {
                "display_title": job["display_title"],
                "display_company": job["display_company"],
                "date_posted": job["date_posted"],
                "posted_at": job["posted_at"],
                "location": job["display_location"],
                "combined_score": job["combined_score"],
                "tier": job["tier"],
                "apply_options": job["apply_options"],
                "display_description": excerpt(job["display_description"], DESCRIPTION_CHARS),
                "matched_terms": job_terms,
                "attribution": attributions(job["sources"], country),
            }
            for job, job_terms in zip(top, terms, strict=True)
        ]
        logger.info("Returned %s of %s jobs", len(results), len(ranked))
        return jsonify({"jobs": results})
    except QuotaExceeded:
        logger.error("Daily API budget reached")
        return json_error(
            "Today's Google Jobs searches are used up, and the other sources found nothing for this search. Please try again tomorrow 🙏",
            503,
        )
    except Exception:
        logger.exception("Search failed")
        return json_error("Something went wrong while searching 🫤. Please try again later.", 500)


@app.teardown_request
def release_search_memory(exc):
    """glibc (Linux) keeps memory freed after a search instead of returning it to the system, so each search
    would leave the server's memory higher. Handing it back keeps the baseline low on a 512 MB server."""
    if request.endpoint == "search_jobs" and _malloc_trim:
        gc.collect()
        _malloc_trim(0)


@app.errorhandler(RequestEntityTooLarge)
def handle_file_size_error(e):
    return json_error("File size exceeds the 2 MB limit.", 413)


@app.errorhandler(429)
def handle_rate_limit(e):
    return json_error("You've reached the search limit for now (10 a minute, 60 a day). Please try again later.", 429)


@app.route("/healthz", methods=["GET"])
@limiter.exempt
def health_check():
    return jsonify({"status": "healthy"}), 200


@app.route("/robots.txt")
def robots_txt():
    return send_from_directory(app.static_folder, "robots.txt")


@app.route("/llms.txt")
def llms_txt():
    """A plain-text summary of the site for AI assistants and agents (https://llmstxt.org)."""
    return send_from_directory(app.static_folder, "llms.txt", mimetype="text/plain")


@app.route("/sitemap.xml")
def sitemap_xml():
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{escape(SITE_URL)}/</loc><changefreq>weekly</changefreq></url>\n"
        "</urlset>\n"
    )
    return Response(xml, mimetype="application/xml")


if __name__ == "__main__":
    app.run(port=5000)
