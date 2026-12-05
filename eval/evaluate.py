"""Score the ranking against the judged CV/job pairs in eval/data/ (see eval/README.md).

    uv run python eval/evaluate.py                         # current settings
    uv run python eval/evaluate.py --model minilm-int8     # another embedding model (src/ranking.py)
    uv run python eval/evaluate.py --model all             # every model, side by side

For each persona the app's own pipeline runs on the frozen job list (merge duplicates, then rank). Metrics:
- NDCG@10: how close the top 10 is to the ideal order of the judge's scores (1.0 = perfect)
- P@10: share of the top 10 judged a good or strong match (score 2-3), out of what was possible
- High-tier precision: share of jobs tiered "High match" that the judge scored 2-3
Component scores are saved in eval/data/scores/<model>.json, so score-combination ideas can be tried offline.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("REDIS_HOST", "")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from config import Config  # noqa: E402
from src import ranking  # noqa: E402
from src.jobs import process_jobs  # noqa: E402
from src.text import preprocess_text  # noqa: E402

DATA = Path(__file__).parent / "data"
COMPONENTS = ["keyword_score", "title_score", "sbert_similarity"]


def load_personas():
    personas = []
    for path in sorted((DATA / "pools").glob("*.json")):
        labels_path = DATA / "labels" / path.name
        if not labels_path.exists():
            continue
        pool = json.loads(path.read_text())
        pool["labels"] = {x["id"]: x["score"] for x in json.loads(labels_path.read_text())}
        personas.append(pool)
    return personas


def app_inputs(pool):
    """CV text and keywords exactly as the app builds them from the form (CV uploaded, no extra keywords)."""
    cv_text = " ".join(preprocess_text(pool["cv_text"]).split()[: Config.CV_TEXT_LIMIT])
    terms = [t.lower() for t in pool["terms"]]
    keywords = list(set(terms + [w for t in terms for w in t.split()]))
    return cv_text, [preprocess_text(k) for k in keywords]


def rank_pool(pool):
    """The app's pipeline on one frozen pool; returns the ranked frame (with `id` and `label` columns)."""
    jobs = [{k: v for k, v in j.items() if k not in ("full_description", "snippet")} for j in pool["jobs"]]
    cv_text, keywords = app_inputs(pool)
    search_terms = [preprocess_text(t) for t in pool["terms"]]
    ranked = pd.DataFrame(
        ranking.rank_job_descriptions(
            process_jobs(jobs), cv_text, keywords, max_jobs=Config.MAX_JOBS_TO_RANK, search_terms=search_terms
        )
    )
    ranked["label"] = ranked["id"].map(pool["labels"]).fillna(0).astype(int)
    ranked["snippet"] = ranked["id"].map({j["id"]: j["snippet"] for j in pool["jobs"]})
    return ranked


def ndcg(labels_in_order, k):
    gains = (2.0 ** np.asarray(labels_in_order, dtype=float)) - 1
    discounts = 1 / np.log2(np.arange(2, len(gains) + 2))
    dcg = (gains[:k] * discounts[:k]).sum()
    ideal = (np.sort(gains)[::-1][:k] * discounts[:k]).sum()
    return dcg / ideal if ideal > 0 else None


def metrics(order_labels, tiers=None):
    labels = np.asarray(order_labels)
    good = labels >= 2
    possible = min(10, int(good.sum()))
    result = {"ndcg10": ndcg(labels, 10), "p10": (good[:10].sum() / possible) if possible else None}
    if tiers is not None:
        high = np.asarray(tiers) == "High match"
        result["high_precision"] = good[high].mean() if high.any() else None
        result["high_count"] = int(high.sum())
    return result


def summarise(rows):
    df = pd.DataFrame(rows)
    return {c: df[c].dropna().mean() for c in ("ndcg10", "p10", "high_precision") if c in df}


def evaluate(model, personas, verbose=True):
    ranking.use_model(model)
    rows, saved, seconds = [], {}, 0.0
    for pool in personas:
        start = time.perf_counter()
        ranked = rank_pool(pool)
        seconds += time.perf_counter() - start
        m = metrics(ranked["label"].tolist(), ranked["tier"].astype(str).tolist())
        rows.append({"persona": pool["key"], **m, "jobs": len(ranked), "good": int((ranked["label"] >= 2).sum())})
        saved[pool["key"]] = ranked[["id", "label", "snippet", "combined_score", *COMPONENTS]].to_dict(orient="records")
    (DATA / "scores").mkdir(exist_ok=True)
    (DATA / "scores" / f"{model}.json").write_text(json.dumps(saved))
    if verbose:
        print(f"\n## {model}  ({seconds:.1f} s ranking time for {len(personas)} searches)")
        print(pd.DataFrame(rows).round(2).to_string(index=False))
    return {"model": model, **summarise(rows), "seconds": round(seconds, 1)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=Config.EMBEDDING_MODEL, help="a key of EMBEDDING_MODELS, or 'all'")
    args = parser.parse_args()
    personas = load_personas()
    models = list(ranking.EMBEDDING_MODELS) if args.model == "all" else [args.model]
    summary = [evaluate(m, personas) for m in models]
    print("\n## Summary (mean over personas)")
    print(pd.DataFrame(summary).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
