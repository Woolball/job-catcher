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

| | Before | After |
|---|---|---|
| NDCG@10 | 0.51 | 0.57 |
| Good matches in top 10 | 50% | 61% |
| "High match" judged good | 13% | 55% |
| Ranking time (14 searches) | 78 s | 27 s |

The change: the 4x smaller int8 version of the same model (equal quality, 2-3x faster); a score of search-word
match plus half-weight CV/ad similarity (TF-IDF and "elite keyword" scores ranked barely better than chance and
were dropped); tiers by rank within each search. Two multilingual models were tested and gave no reliable gain.
