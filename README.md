<div style="float: left;">
   <img src="/static/favicon/favicon-48x48.png">
</div>
<h1>Job Catcher</h1>

Job Catcher is a web application that allows users to rank job postings based on their CV text. It is ultimately a retrieval and reranking pipeline. It first retrieves a pool of job postings, then ranks the results by combining several semantic and classical approaches for an optimal match with the user profile.

**See the live website: https://job-catcher.onrender.com/**

## Features
- **Job Aggregator**: Searches several sources in parallel (Google Jobs via SerpApi, Adzuna, the public job services of Sweden and Germany, and Jobicy for remote jobs) and merges ads listed on several sites.
- **Matching**: Reranks the results by how well each ad fits the CV: the search words found in the ad, plus semantic similarity between CV and ad (a sentence-transformers model, int8, run with ONNX Runtime). Tuned and checked on a judged test set; see [eval/README.md](eval/README.md).
- **Web Interface**: A simple, private web interface. No accounts, no tracking.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`).

```bash
git clone https://github.com/Woolball/job-catcher.git
cd job-catcher
uv sync                 # creates .venv with the exact locked dependencies
cp .env.example .env    # then add your SERP_API_KEY
uv run flask --app app run
```

Open http://127.0.0.1:5000. Job ads are retrieved through [SerpApi](https://serpapi.com/google-jobs-api) (free tier available). Redis is optional: without it, caching and rate limiting use in-process memory.

### Using the app
- **Job titles:** up to 5, comma-separated (e.g. "product manager, program manager"). Each title is one search.
- **CV (optional):** PDF, DOCX, RTF or TXT, up to 2 MB. It is read in memory and never stored.
- **Preferred / exclude keywords:** boost or remove jobs containing these terms.

Results show the top 50 jobs, each tagged High match (top 10%), Mid match, Tiny maybe or Low match by its rank in the search, with an excerpt of the ad and up to 5 "why it matched" terms: CV words and phrases found in the ad (computed in [`src/explain.py`](src/explain.py)).

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)); defaults live in [`config.py`](config.py).

| Variable | Purpose | Default |
|---|---|---|
| `SERP_API_KEY` | SerpApi key (required for the default fetcher) | — |
| `SOURCES` | Job sources to use, comma-separated (see below) | `serpapi,adzuna,jobtech,bundesagentur,jobicy` |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free key from [developer.adzuna.com](https://developer.adzuna.com); Adzuna is skipped without it | — |
| `SERPAPI_DAILY_CALL_LIMIT` | Maximum SerpApi calls per day; past it, searches use only the free sources | `50` |
| `REDIS_HOST` / `REDIS_PORT` | Optional Redis for shared cache and rate limits | empty / `6379` |
| `CACHE_TTL_SECONDS` | How long identical searches are cached | `21600` (6 h) |
| `DUMP_RESULTS` | Write ranked results to `data/dump_search.csv` (local debugging) | `false` |
| `SITE_URL` | Public address used in the canonical link, sharing tags and `/sitemap.xml` | `https://job-catcher.onrender.com` |

To experiment with the matching logic, see [`src/ranking.py`](src/ranking.py).

### Job sources

| Source | Covers | Cost |
|---|---|---|
| `serpapi` | Google Jobs, most countries | Paid per call (SerpApi plan) |
| `adzuna` | 19 countries incl. AU, NZ, PL (description snippets; each ad shows an Adzuna credit, as its terms require) | Free key |
| `jobtech` | Sweden (Arbetsförmedlingen) | Free |
| `bundesagentur` | Germany (Bundesagentur für Arbeit; unofficial API) | Free |
| `jobicy` | Remote jobs open to the searched country | Free |

All enabled sources run in parallel; a failing source is skipped, never fatal. Duplicates across sources are merged, keeping the fullest description and every apply link. Each search logs one `Coverage:` line (jobs per source, jobs only that source found), so you can see which sources earn their place.

To add a source, add a module in [`src/fetchers/`](src/fetchers/__init__.py) with `NAME`, `supports(country)` and `async search(session, term, country, region)`, record a trimmed real response in `tests/fixtures/`, and add it to `QUICK`/`MATRIX` in `scripts/probe_sources.py`.

`scripts/probe_sources.py` measures coverage and quality with real searches (`--paid` includes SerpApi). Its `--quick` mode runs weekly in GitHub Actions and fails if a free source breaks.

## Development

```bash
uv run pytest                          # tests (no paid API calls)
uv run ruff check . && uv run ruff format .   # lint and format
./scripts/export-requirements.sh       # after changing dependencies (Render installs from requirements.txt)
```

## Deployment

Hosted on [Render](https://render.com/) as a Python web service: build command `pip install -r requirements.txt`, start command `gunicorn app:app` (settings in [`gunicorn.conf.py`](gunicorn.conf.py)), health check `/healthz`.

## Contributing

Contributions are welcome! Please fork this repository and submit a pull request for review.

## License

This project is licensed under the terms of the GNU Affero General Public License (AGPL) v3.0.

### Commercial Use

For commercial use or licensing inquiries, please contact [ammar.halabi@gmail.com].

## Acknowledgements

- This project uses the [**JobSpy**](https://github.com/Bunsly/JobSpy) package for job scraping.
- **SentenceTransformers** provides the core semantic-matching mechanism. Particularly, the mini models (e.g., [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) provides a great balance between performance and efficiency.
- **The Elite Keyword Matching** mechanism is inspired by: Susan, S., Sharma, M., & Choudhary, G. ([2024](https://doi.org/10.4114/intartif.vol27iss74pp117-132)). Uniqueness meets Semantics: A Novel Semantically Meaningful Bag-of-Words Approach for Matching Resumes to Job Profiles. Inteligencia Artificial, 27(74), 117–132.