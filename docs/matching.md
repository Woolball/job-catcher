# How matching works

This page explains how Job Catcher decides which jobs to show first. Each section starts in plain language; the technical details follow underneath.

The ranking code is in [`src/ranking.py`](../src/ranking.py) and the "why it matched" terms in [`src/explain.py`](../src/explain.py).

## In short

Job Catcher gives every job a score between 0 and 1 from two things:

1. **Search words**: how many of your job-title words and preferred terms appear in the ad, plus a bonus when the ad's title contains a job title you searched for.
2. **Meaning**: how close the ad is to your CV in meaning, judged by a small AI language model. This catches ads that describe your experience in different words.

The search words count twice as much as the meaning. Jobs are sorted by this score, and the top 50 are shown with a tag that says where they rank within your search.

If you don't upload a CV, your search words stand in for it.

## The pipeline, step by step

### 1. Fetch from every source at once

Every job source that covers your country is asked at the same time, once per job title (up to 5 titles). A source that fails or takes longer than 25 seconds is skipped. Ads older than the "Posted" period you chose are dropped. See [sources.md](sources.md).

### 2. Merge duplicates

The same job is often listed on several boards. Two ads count as the same job when they have the same company and almost the same title. They become one result that keeps the fullest description and every apply link (one per job board). Ads from known spam job boards, and ads with no usable link, are dropped.

*Details:* the company is compared by the first word of its name ("Acme AG" = "Acme"), and titles by a fuzzy text ratio of at least 85 out of 100 (rapidfuzz).

### 3. Keep jobs with required words and without excluded words

Jobs that contain any of your excluded terms are removed. The server also supports required terms (a job must contain all of them), though the form doesn't currently show that field.

*Details:* all matching works on whole words and phrases, on lowercased text with punctuation removed. Excluding "intern" does not hide "international".

### 4. Keyword score

The keyword score is the share of your search words found in the ad, from 0 (none) to 1 (all).

*Details:* the list of search words is built from your job titles, each word of those titles, and your preferred terms. Preferred terms you typed yourself are counted twice, so they weigh more.

### 4b. Job title bonus

An ad whose title contains one of the job titles you searched for ("Senior Product Designer" when you searched "product designer") gets a bonus. A matching title is the strongest single sign that the job is the kind you want.

*Details:* the title match is 1 or 0 (whole words, like the keyword score). The search-word part of the score is `(keyword score + 0.5 × title match) / 1.5`. Results barely change for bonus weights between 0.25 and 1.

### 5. Pre-selection when there are many jobs

Comparing meaning is the slow step. If more than 150 jobs are left, only the 150 best word matches go on to the next step.

*Details:* jobs are ordered by keyword score, then by a cheap TF-IDF word-overlap score between the CV and the ad (stopwords removed in the CV's language). The limit is the `MAX_JOBS_TO_RANK` setting.

### 6. Semantic similarity

A small AI language model turns the CV and each ad into a list of numbers that represents their meaning, and the two are compared. Ads that talk about the same kind of work score higher, even when they use different words.

*Details:*

- Model: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), in its int8 (quantised) form, run with ONNX Runtime on the server's CPU. No PyTorch, and no text is sent to an outside AI service.
- The model reads at most 256 tokens at a time, so texts are embedded in chunks: up to about 500 tokens of each ad (2 chunks) and about 1,000 tokens of the CV (4 chunks). The chunk embeddings are averaged into one embedding per text.
- Similarity is the cosine similarity of the two embeddings.
- The model reads English far better than German or Swedish, so an ad in another language than the CV gets a lower similarity whether or not it fits. To remove that bias, each ad's language is detected and the similarities of each language are shifted so that their middle value (median) matches the middle value of the whole search. The order within a language stays the same. A language with fewer than 3 ads in the search is left as it is, because one or two ads have no meaningful middle.
- The result is stretched to 0..1 using the range seen on real CV/ad pairs (0.21 to 0.58, the 5th to 95th percentile), and clipped.
- Only one search computes embeddings at a time, which keeps memory use predictable on a small server.
- The model reads one chunk per run, so an ad's embedding depends only on its own text, never on the other ads in the search. (The int8 model scales its numbers over everything it reads in one run; with 4 chunks per run, scores shifted by about 0.008 depending on which ads shared a run.)
- Computing embeddings is almost all of a search's processing time (97% on the evaluation set), so each ad's embedding is kept in memory, keyed by a fingerprint of its text, for the 2,000 most recently used ads (about 3.4 MB; the `EMBEDDING_CACHE_SIZE` setting). The same ad seen again (a search re-run with other filters, another title or city that finds some of the same jobs, another visitor, or the 12-hour job-list cache) is not recomputed, with exactly the same score. A repeated search ranks about 15 times faster; what remains is the CV, whose embedding is never kept: it is used for its own search only.

### 7. Combined score

```
search words   = (keyword score + 0.5 × title match) / 1.5
combined score = (search words + 0.5 × semantic score) / 1.5
```

All parts are between 0 and 1, so the combined score is too. The weights were chosen on the evaluation set described below.

### 8. Tiers by rank within the search

Each job gets a tag based on its place in your results, not on its raw score:

| Tag | Position in the results |
|---|---|
| High match | Top 10% |
| Mid match | Up to 35% |
| Tiny maybe | Up to 70% |
| Low match | The rest |

Raw scores vary a lot from one search to another (language, how detailed the CV is), so the same number does not mean the same thing everywhere. Ranks do. Jobs with equal scores get the better tag.

### 9. "Why it matched"

Each of the top 50 jobs lists up to 5 words or two-word phrases from your CV that also appear in the ad.

*Details:*

- Common words that appear in almost every CV and ad ("experience", "team", "skills") are not shown on their own, but still count inside phrases ("project management").
- Terms found in fewer of your results are shown first, because they say more about that particular job than words every result shares. Phrases get a small bonus over single words, and a phrase replaces the single words it contains.
- This step uses simple word lookups and adds almost no time to a search.

## How it was tuned

The current method was chosen by measuring, not guessing. The [ranking evaluation](../eval/README.md) is a fixed set of 14 real, anonymised CVs, each with a frozen list of jobs from the search its owner would run, and a 0-3 relevance judgment for every CV/job pair. It reports:

- **NDCG@10**: how well the top 10 are ordered (1.0 = perfect).
- **Good matches in top 10**: the share of the first 10 results judged a good or strong match.
- **"High match" judged good**: how often the High match tag is right.

Results, December 2026 (14 personas, 523 judged jobs), from [eval/README.md](../eval/README.md):

| | First version | Earlier December 2026 | Now |
|---|---|---|---|
| NDCG@10 | 0.51 | 0.57 | 0.61 |
| Good matches in top 10 | 50% | 61% | 66% |
| "High match" judged good | 13% | 55% | 58% |
| Ranking time (14 searches) | 78 s | 27 s | 25 s |

The first version also mixed in TF-IDF and "elite keyword" scores between the CV and the ad and used fixed score thresholds for the tags. Those scores ranked barely better than chance and were dropped. Switching to the int8 version of the same model gave equal quality at 2-3 times the speed.

The latest step added the job title bonus and lined up the similarity of ads in different languages. It improved 8 of the 14 test searches and hurt 2. About half of the test ads are in German or Swedish while the CVs are in English, which is why the language step matters.

Eleven other embedding models were also tested, including multilingual ones, plus "static" models that are much faster, and a second-pass "reranker" model. None ranked better than the current model, and nearly all are slower or need more memory. The full comparison is in [eval/README.md](../eval/README.md).

Reading one chunk per model run (needed for the embedding cache, see above) gives NDCG@10 0.56, 61% and 54%. The whole difference is one persona with no good matches at all (engineering manager), whose order of weak matches changed; there the full-precision model gives the same result as now. Across batch sizes 1 to 8, NDCG@10 varies between 0.56 and 0.57 and "High match" judged good between 52% and 55%, so differences this small are noise.

## Changing the ranking

Run the evaluation before and after any change to scoring, weights, tiers or the model, and keep a change only if the numbers improve:

```bash
uv run python eval/evaluate.py                 # current settings
uv run python eval/evaluate.py --model all     # compare embedding models
```

The evaluation data (CVs, job lists, judgments) is third-party content, so it stays on the machine that built it and is not in the repository. See [eval/README.md](../eval/README.md) for how to build it.
