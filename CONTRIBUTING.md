# Contributing

Thanks for helping. Issues and pull requests are welcome on [GitHub](https://github.com/Woolball/job-catcher).

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Woolball/job-catcher.git
cd job-catcher
uv sync                 # installs the exact locked dependencies, including dev tools
cp .env.example .env    # keys are optional; the free sources work without them
uv run flask --app app run
```

## Before you open a pull request

```bash
uv run ruff check .                 # lint
uv run ruff format .                # format
uv run pytest                       # tests (offline, no paid API calls)
```

CI runs the same checks on every pull request (with `ruff format --check`), and also checks that `requirements.txt` matches `uv.lock`. If you add or change a dependency, edit `pyproject.toml`, then run:

```bash
uv lock
./scripts/export-requirements.sh    # Render installs from requirements.txt
```

Tests must not call real job sources or paid APIs. Source tests run against recorded responses in `tests/fixtures/`.

## Ranking changes

Any change to scoring, weights, tiers or the embedding model must be checked with the ranking evaluation, before and after:

```bash
uv run python eval/evaluate.py
```

Include the before and after numbers in the pull request. A change that doesn't improve them shouldn't be merged. See [eval/README.md](eval/README.md) for how the test set is built, and [docs/matching.md](docs/matching.md) for how ranking works.

## New job sources

See [docs/sources.md](docs/sources.md#adding-a-source).

## Commit style

- One topic per commit.
- The subject line says, in plain English and the imperative mood, what changes for the user or the project, for example: `Add Adzuna as a job source (AU, NZ, PL and 16 more countries)` or `Cap SerpApi at 50 calls a day for the Free plan`. No prefixes like `feat:`; no version numbers.
- If more is needed, add a blank line and a short body: what changed and why, as bullet points if there are several things.
- Mention the issue it addresses, for example `Addresses #7.`
- Add notable changes to the `[Unreleased]` section of [CHANGELOG.md](CHANGELOG.md).
