<div style="float: left;">
   <img src="/static/favicon/favicon-48x48.png">
</div>
<h1>Job Catcher</h1>

Job Catcher is a free job-search website. You enter one or more job titles and a country, optionally upload your CV, and it searches several job sources at once, then sorts the results by how well each ad fits you.

**Live site: https://job-catcher.onrender.com/**

## Features

- **Several job sources in one search**: Google Jobs, Adzuna, the public job services of Sweden and Germany, and remote jobs from Jobicy. The same ad listed on several sites is shown once, with every apply link.
- **Ranking by fit**: jobs are sorted by how many of your search words they contain and how close their content is to your CV. Each result is tagged High match, Mid match, Tiny maybe or Low match.
- **"Why it matched"**: each job shows up to 5 words or phrases from your CV that also appear in the ad, plus an excerpt of the ad.
- **Private**: no accounts, cookies, analytics or trackers. Your CV is read in memory and never stored.
- **Filters**: up to 5 job titles per search, a town or region, how recent the ads are, preferred terms and terms to exclude.

## How it works

When you search, Job Catcher asks every job source that covers your country in parallel, merges duplicate ads, drops ads that contain words you excluded, and scores the rest: a share of your search words found in the ad, plus a semantic similarity between your CV and the ad computed by a small AI language model (all-MiniLM-L6-v2) running on the server. The top 50 jobs are shown, best first. The details are in [docs/matching.md](docs/matching.md).

## Job sources

| Source | Coverage | Key needed |
|---|---|---|
| `serpapi` (Google Jobs) | About 100 countries | Yes, paid per call ([SerpApi](https://serpapi.com/google-jobs-api)) |
| `adzuna` | 19 countries, incl. Australia, New Zealand and Poland | Yes, free ([developer.adzuna.com](https://developer.adzuna.com)) |
| `jobtech` | Sweden (Arbetsförmedlingen) | No |
| `bundesagentur` | Germany (Bundesagentur für Arbeit) | No |
| `jobicy` | Remote jobs open to the searched country | No |

A source without its key is skipped, and a failing source never breaks a search. Each source's quirks, and how to add a new one, are in [docs/sources.md](docs/sources.md).

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/) (`brew install uv` or `pip install uv`).

```bash
git clone https://github.com/Woolball/job-catcher.git
cd job-catcher
uv sync                 # creates .venv with the exact locked dependencies
cp .env.example .env    # then add your keys (all optional)
uv run flask --app app run
```

Open http://127.0.0.1:5000. Without any key, the free sources still work (Sweden, Germany and remote jobs). The first search downloads the AI model (about 25 MB). Redis is optional: without it, caching and rate limiting use the app's own memory.

## Configuration

All settings are environment variables (see [`.env.example`](.env.example)). Defaults and the less common settings live in [`config.py`](config.py).

| Variable | Purpose | Default |
|---|---|---|
| `SOURCES` | Job sources to use, comma-separated | `serpapi,adzuna,jobtech,bundesagentur,jobicy` |
| `SERP_API_KEY` | SerpApi key for Google Jobs | empty (Google Jobs off) |
| `SERPAPI_DAILY_CALL_LIMIT` | Most paid SerpApi calls per day; past it, only the free sources are used | `50` |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Free Adzuna key | empty (Adzuna off) |
| `REDIS_HOST`, `REDIS_PORT` | Optional Redis for a shared cache and rate limits | empty, `6379` |
| `CACHE_TTL_SECONDS` | How long a source's results for the same search are reused | `43200` (12 h) |
| `SEARCH_RATE_LIMIT` | Searches allowed per visitor | `10 per minute;60 per day` |
| `SITE_URL` | Public address used in the canonical link, sharing tags and `/sitemap.xml` | `https://job-catcher.onrender.com` |
| `SENTRY_DSN` | Optional: send error reports to [Sentry](https://sentry.io) (never CVs, form text, IPs or API keys; see `src/monitoring.py`) | empty (off) |
| `DUMP_RESULTS` | Write ranked results to `data/dump_search.csv` (local debugging only) | `false` |

## Tests

```bash
uv run pytest           # all tests, offline (no paid API calls)
```

- **Weekly sources check**: a GitHub Actions job ([`sources-check.yml`](.github/workflows/sources-check.yml)) runs one real search per free source every Monday with `scripts/probe_sources.py --quick`, and also checks whether SerpApi's list of Google Jobs countries changed. If anything breaks, the run fails and GitHub emails the repository owner. Run `uv run python scripts/probe_sources.py` locally for a full coverage report (`--paid` adds SerpApi).
- **Ranking evaluation**: a judged test set of 14 CVs and 523 jobs that measures ranking quality. Run it before and after any ranking change; see [eval/README.md](eval/README.md).
- **CI**: every push and pull request runs lint, format check, a check that `requirements.txt` matches `uv.lock`, and the tests ([`ci.yml`](.github/workflows/ci.yml)).

## Deployment

The live site runs on [Render](https://render.com/): a Python web service plus a free Key Value (Redis) instance, both described in [`render.yaml`](render.yaml).

- **Build**: installs `requirements.txt` (after changing dependencies, run `./scripts/export-requirements.sh` to regenerate it from `uv.lock`) and downloads the AI model, so a new version starts without fetching it.
- **Start**: `gunicorn app:app` (one worker with 4 threads, so only one copy of the AI model is in memory; settings in [`gunicorn.conf.py`](gunicorn.conf.py)).
- **Health check path**: `/healthz`.
- **Environment variables**: the keys from the table above are set in the Render dashboard. `MALLOC_ARENA_MAX=2` keeps memory flat over many searches; `HF_HOME` keeps the downloaded model inside the project folder.

Auto-deploy runs after CI: a push to `master` goes live once the [CI checks](.github/workflows/ci.yml) pass.

## Contributing and security

See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). Changes are listed in [CHANGELOG.md](CHANGELOG.md).

## Licence

GNU AGPL v3. See [LICENSE](LICENSE).

## Acknowledgements

Semantic matching uses the [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model from [Sentence Transformers](https://www.sbert.net/), run with [ONNX Runtime](https://onnxruntime.ai/).
