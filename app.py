import asyncio
import importlib
import logging

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.middleware.proxy_fix import ProxyFix

from config import Config
from src.fetchers import QuotaExceeded
from src.ranking import rank_job_descriptions
from src.utils import InputError, dump_ranked_jobs, process_job_dataframe, validate_and_clean_input

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

Config.validate()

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


def load_fetcher(name):
    """Import only the configured fetcher, so unused fetchers' dependencies are never needed."""
    try:
        module = importlib.import_module(f"src.fetchers.{name}")
    except ModuleNotFoundError as e:
        raise RuntimeError(f"Unknown or unavailable fetcher '{name}': {e}") from e
    if not hasattr(module, "fetch_jobs"):
        raise RuntimeError(f"Fetcher '{name}' has no fetch_jobs function")
    logger.info("Using the %s job fetcher", name)
    return module.fetch_jobs


fetch_jobs = load_fetcher(Config.FETCHER_NAME)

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
    return render_template("home.html", country_hint=country_hint)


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
        jobs_df = asyncio.run(
            fetch_jobs(form_input["search_terms"], form_input["country"], form_input["region"], form_input["interval"])
        )
        if jobs_df.empty:
            return jsonify({"jobs": [], "message": "No jobs found 😔. Please try different terms or locations."})

        jobs_df = process_job_dataframe(jobs_df)
        ranked = rank_job_descriptions(
            jobs_df,
            form_input["cv_text"],
            form_input["preferred_keywords"],
            form_input["required_keywords"],
            form_input["exclude_keywords"],
        )
        if ranked.empty:
            return jsonify({"jobs": [], "message": "No jobs left after applying your exclusions."})
        if Config.DUMP_RESULTS:
            dump_ranked_jobs(ranked, Config.DUMP_FILE_NAME)

        columns = ["display_title", "display_company", "date_posted", "combined_score", "tier", "apply_options"]
        top = ranked[columns].head(Config.RESULTS_WANTED).copy()
        top["tier"] = top["tier"].astype(str)
        logger.info("Returned %s of %s jobs", len(top), len(ranked))
        return jsonify({"jobs": top.to_dict(orient="records")})
    except QuotaExceeded:
        logger.error("Daily API budget reached")
        return json_error("Job Catcher has reached its daily search limit. Please try again tomorrow 🙏", 503)
    except Exception:
        logger.exception("Search failed")
        return json_error("An unexpected error occurred while fetching jobs 🫤. Please try again later.", 500)


@app.errorhandler(RequestEntityTooLarge)
def handle_file_size_error(e):
    return json_error("File size exceeds the 2 MB limit.", 413)


@app.errorhandler(429)
def handle_rate_limit(e):
    return json_error("Too many searches. Please wait a minute and try again.", 429)


@app.route("/healthz", methods=["GET"])
@limiter.exempt
def health_check():
    return jsonify({"status": "healthy"}), 200


@app.route("/robots.txt")
def robots_txt():
    return send_from_directory(app.static_folder, "robots.txt")


if __name__ == "__main__":
    app.run(port=5000)
