# <img src="static/favicon/favicon-48x48.png" width="32" height="32" alt=""> Job Catcher

A free job-search website. Enter a job title and a country, optionally upload your CV, and Job Catcher searches several job sources at once and puts the jobs that fit you best first.

**Live site: https://job-catcher.onrender.com/**

## What it does

- **One search, several sources**: Google Jobs, Adzuna, the public job services of Sweden and Germany, and remote jobs from Jobicy. An ad listed on several sites is shown once, with every apply link.
- **Best fit first**: each job is tagged High match, Mid match, Tiny maybe or Low match, and shows the words from your CV it also mentions.
- **Private**: no accounts, cookies or trackers; usage notes are anonymous and stay in the server's own logs. Your last search is remembered on your own device only. Your CV is read in memory and never stored.

## How matching works

Each job gets a score from two parts:

1. **Search words**: how many of your job titles, their words and your preferred terms appear in the ad, plus a bonus when the ad's title contains a job title you searched for.
2. **Meaning**: how close the ad is to your CV, judged by a small AI model ([all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) running on the server. Ads in other languages than your CV are compared on a level footing.

The method was chosen by measuring it against 14 real CVs and 523 judged jobs. The details are in [docs/matching.md](docs/matching.md) and [eval/README.md](eval/README.md).

## Job sources

| Source | Coverage | Key |
|---|---|---|
| `serpapi` (Google Jobs) | About 100 countries | [SerpApi](https://serpapi.com/google-jobs-api) key (free plan or paid) |
| `adzuna` | 19 countries, including Australia, New Zealand and Poland | Free [Adzuna](https://developer.adzuna.com) key |
| `thejobsapi` | The US, Canada, the UK, Australia and Germany; up to 59 countries if your plan has them | The [Jobs API](https://thejobsapi.com) key (paid, 14-day free trial) |
| `jobtech` | Sweden (Arbetsförmedlingen) | None |
| `bundesagentur` | Germany (Bundesagentur für Arbeit) | None |
| `jobicy` | Remote jobs open to the searched country | None |

A source without its key is skipped, and a failing source never breaks a search. To add a source, see [docs/sources.md](docs/sources.md).

## Run it locally

You need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Woolball/job-catcher.git
cd job-catcher
uv sync                 # installs the exact locked dependencies
cp .env.example .env    # add keys here (all optional)
uv run flask --app app run
```

Open http://127.0.0.1:5000. Without keys, Sweden, Germany and remote jobs still work. On its first start the app downloads the AI model (about 25 MB).

## Settings

Settings are environment variables; see [`.env.example`](.env.example). The main ones:

| Variable | Purpose | Default |
|---|---|---|
| `SERP_API_KEY` | Google Jobs via SerpApi | empty (off) |
| `SERPAPI_DAILY_CALL_LIMIT` | Most SerpApi calls per day; after that, only the other sources are used | `100` |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Adzuna | empty (off) |
| `THEJOBSAPI_KEY` | The [Jobs API](https://thejobsapi.com/sign-up) (paid, with a free trial) | empty (off) |
| `THEJOBSAPI_COUNTRIES` | Countries The Jobs API is asked for; list only those in your plan | `us,ca,gb,au,de` |
| `THEJOBSAPI_DAILY_JOB_LIMIT`, `THEJOBSAPI_DAILY_CALL_LIMIT` | Most jobs and requests The Jobs API is asked for per day; after that, only the other sources are used | `300`, `150` |
| `SOURCES` | Which sources to use | all six |
| `REDIS_HOST`, `REDIS_PORT` | Optional Redis for the cache and rate limits; without it, the app's own memory is used | empty, `6379` |
| `SENTRY_DSN` | Optional error reports to [Sentry](https://sentry.io), never with CVs, form text, IP addresses or keys | empty (off) |
| `SITE_URL` | Public address for sharing tags and the sitemap | `https://job-catcher.onrender.com` |

Rate limits, cache time and the other settings are in [`config.py`](config.py).

## Checks

- `uv run pytest` runs all tests offline, without paid API calls.
- Every push runs lint, format check, a check that `requirements.txt` matches `uv.lock`, and the tests ([`ci.yml`](.github/workflows/ci.yml)).
- Every Monday, a real search is run on each free source ([`sources-check.yml`](.github/workflows/sources-check.yml)); GitHub emails the owner if one breaks.
- Before and after any ranking change, run `uv run python eval/evaluate.py` ([eval/README.md](eval/README.md)).

## Deployment

The site runs on [Render](https://render.com/) as described in [`render.yaml`](render.yaml): one web service (512 MB) and a free Redis. A push to `master` goes live once CI passes. The build downloads the AI model, so the app starts without fetching it. After changing dependencies, run `./scripts/export-requirements.sh` to update `requirements.txt`.

## More

[CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md) · Licence: [GNU AGPL v3](LICENSE)
