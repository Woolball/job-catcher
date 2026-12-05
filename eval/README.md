# Ranking evaluation

A fixed test set for measuring how well Job Catcher ranks jobs for a CV, so ranking changes are decided on evidence.

- **Personas** (`personas.py`): 14 real, anonymised CVs from the public LiveCareer resume collection, each with
  the search its owner would run (Germany, Sweden or remote jobs, so the job lists use only free sources).
- **Job lists** (`collect.py`): a frozen snapshot of each search's results (up to 50 jobs). A quarter of the jobs
  get a 500-character description for the ranker, as Adzuna provides, while judges see the full ad.
- **Judgments**: a strong language model scored every CV/job pair 0-3 (no / weak / good / strong match), assuming
  the candidate speaks the ad's language and that home-country licences count at the same level. The test is
  about matching skills and experience, which is all the ranking can see. `show_pool.py <persona>` prints what
  the judge saw.
- **Scoring** (`evaluate.py`): runs the app's own pipeline on each list and reports NDCG@10, the share of good
  matches in the top 10, and how often "High match" jobs are judged good.

Everything in `eval/data/` (CVs, job lists, judgments, scores) stays on the machine that built it and is
git-ignored: the CVs and ads are third-party content.

```bash
uv run python eval/evaluate.py                 # current settings
uv run python eval/evaluate.py --model all     # compare embedding models
python eval/collect.py                         # rebuild missing job lists (run in Linux/Docker for Sweden)
```

Results, December 2026 (14 personas, 523 judged jobs):

| | First version | Previous | Current |
|---|---|---|---|
| NDCG@10 | 0.51 | 0.57 | 0.60 |
| Good matches in top 10 | 50% | 61% | 66% |
| "High match" judged good | 13% | 55% | 59% |
| Ranking time (14 searches) | 78 s | 27 s | 23 s |

First version to "previous": the 4x smaller int8 version of the same model (equal quality, 2-3x faster); a score of
search-word match plus half-weight CV/ad similarity (TF-IDF and "elite keyword" scores ranked barely better than
chance and were dropped); tiers by rank within each search. "Current" adds the two score changes below and reads one
text chunk per model run (batch size 1), which the embedding cache needs.

## Model and score comparison, December 2026

Half of the judged ads are German or Swedish, every CV is English, and most good matches are in those ads.
minilm-int8 separates good from poor English ads (cosine 0.51 vs 0.41) but not German or Swedish ones, which also
score lower overall. Two cheap score changes:

- **Job title bonus**: search-word part = `(keyword share + 0.5 x searched title in ad title) / 1.5`.
  Bonus weights 0.25 to 1 give NDCG@10 0.608 to 0.621.
- **Language centring**: each ad language with at least 3 ads in the search has its similarities shifted so its
  median matches the search's median. Language guesses take ~0.01 s for all ads.

| Score (minilm-int8) | NDCG@10 | P@10 | High precision | vs previous [95% CI] | Better / worse |
|---|---|---|---|---|---|
| Previous | 0.571 | 0.606 | 0.554 | | |
| + title bonus | 0.596 | 0.621 | 0.575 | +0.024 [-0.033, +0.077] | 7 / 2 |
| + both (batch size 4) | 0.611 | 0.656 | 0.575 | +0.040 [-0.012, +0.091] | 8 / 2 |
| Previous, batch size 1 | 0.558 | 0.606 | 0.536 | -0.013 [-0.051, +0.012] | 3 / 3 |
| **Current: both, batch size 1** | 0.604 | 0.663 | 0.593 | +0.032 [-0.034, +0.093] (+0.045 vs previous at batch 1) | 8 / 4 |

CIs resample personas (10,000 draws). Minimum language group size, NDCG@10 at batch size 4 / 1: 1-2: 0.618 /
0.604; 3-4: 0.611 / 0.604; 5-8: 0.606 / 0.603; 10+: 0.601 / 0.610. The steps come from two searches with 2 and 4
English ads among German ones. Score ties are common, and their order alone moves the previous score between 0.571
and 0.582. The persona that loses most (nurse) searched an English title while its good matches are Swedish ads.

No gain: other semantic weights (flat 0.25-0.5, worse above), max instead of mean over chunks (-0.011), only the
first 254 tokens of each ad (-0.034, half the CPU), fewer CV tokens (noise), BM25 instead of keyword share (-0.01).

**Embedding models**, each with its own calibration range (5th-95th percentile; `evaluate.py --model` keeps the
minilm-int8 range, so its numbers differ slightly). CI: current score vs previous score with minilm-int8. CPU:
semantic step on an Apple Silicon Mac relative to minilm-int8 (about 25 s for 14 searches). Memory: peak anon memory
over an idle app (~143 MB) on linux/amd64, 3 largest searches.

| Model | NDCG@10 previous | NDCG@10 current | P@10 current | High prec. current | CI | File | x86 peak extra | CPU | Licence |
|---|---|---|---|---|---|---|---|---|---|
| minilm-int8 | 0.571 | **0.611** | 0.656 | 0.575 | +0.040 [-0.012, +0.091] | 23 MB | 104 MB | 1x | Apache-2.0 |
| minilm (fp32) | 0.562 | 0.595 | 0.656 | 0.607 | +0.023 [-0.042, +0.083] | 90 MB | - | 2.4x | Apache-2.0 |
| minilm-l12-int8 | 0.535 | 0.581 | 0.640 | 0.537 | +0.010 [-0.063, +0.073] | 34 MB | 132 MB | 1.9x | Apache-2.0 |
| bge-small-int8 (v1.5) | 0.531 | 0.589 | 0.650 | 0.604 | +0.017 [-0.076, +0.099] | 34 MB | 225 MB | 2.7x | MIT |
| gte-small-int8 | 0.536 | 0.581 | 0.652 | 0.589 | +0.009 [-0.077, +0.083] | 34 MB | 228 MB | 2.7x | MIT |
| e5-small-v2-int8 | 0.523 | 0.562 | 0.623 | 0.557 | -0.009 [-0.091, +0.062] | 34 MB | - | 2.7x | MIT |
| arctic-xs-int8 | 0.543 | 0.558 | 0.627 | 0.586 | -0.013 [-0.113, +0.074] | 23 MB | 227 MB | 1.4x | Apache-2.0 |
| arctic-s-int8 | 0.569 | 0.588 | 0.637 | 0.579 | +0.017 [-0.055, +0.081] | 34 MB | - | 2.7x | Apache-2.0 |
| mxbai-xsmall-int8 | 0.537 | 0.586 | 0.640 | 0.571 | +0.015 [-0.047, +0.073] | 24 MB | - | 1.4x | Apache-2.0 |
| bge-micro-int8 (v2) | 0.534 | 0.577 | 0.610 | 0.579 | +0.005 [-0.081, +0.078] | 17 MB | - | 0.65x | MIT |
| multilingual-minilm-int8 | 0.569 | 0.598 | 0.637 | 0.595 | +0.026 [-0.034, +0.084] | 118 MB | 481 MB | 1.8x | Apache-2.0 |
| multilingual-e5-small-int8 | 0.521 | 0.564 | 0.631 | 0.493 | -0.008 [-0.081, +0.059] | 118 MB | - | 2.5x | MIT |

512-token models (bge, gte, e5, arctic) double the peak memory (attention over 512 tokens). multilingual-minilm takes
~400 MB just to load (250,000-word vocabulary). multilingual-e5-small fp32 scores the same as int8.

**Static embeddings** (one stored vector per word, numpy only) are ~25x faster than minilm-int8 but clearly worse
(previous score):

| Static model | NDCG@10 | vs minilm-int8 [95% CI] | File | Licence |
|---|---|---|---|---|
| potion-base-8M | 0.490 | -0.082 [-0.143, -0.024] | 30 MB | MIT |
| potion-base-32M | 0.488 | -0.084 [-0.147, -0.025] | 129 MB | MIT |
| potion-retrieval-32M | 0.508 | -0.064 [-0.124, -0.009] | 129 MB | MIT |
| static-retrieval-mrl-en-v1 | 0.509 | -0.062 [-0.118, -0.007] | 125 MB | Apache-2.0 |
| potion-multilingual-128M | 0.497 | -0.075 [-0.131, -0.026] | 512 MB | MIT |
| static-similarity-mrl-multilingual-v1 | 0.503 | -0.068 [-0.124, -0.019] | 434 MB | Apache-2.0 |

Keyword share alone, with similarity only breaking ties, already scores 0.584: the embedding mainly orders jobs with
equal keyword share, so a weaker embedding loses directly.

**Reranking** the top 20 with ms-marco-MiniLM-L-6-v2 (int8, 23 MB, Apache-2.0): -0.131 [-0.215, -0.046] with the CV
as the query, and about 50 s of extra CPU. Larger rerankers do not fit in 512 MB.
