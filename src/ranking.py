import logging

import numpy as np
import onnxruntime as ort
import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tokenizers import Tokenizer

from .utils import detect_language, remove_stopwords

logger = logging.getLogger(__name__)

# The sentence-transformers model, run with ONNX Runtime instead of PyTorch: same embeddings,
# a fraction of the memory and install size.
SEMANTIC_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_SEQ_LENGTH = 256  # the model's sentence_bert_config.json
EMBEDDING_DIM = 384
BATCH_SIZE = 8  # small batches keep peak memory low on a 512 MB server

tokenizer = Tokenizer.from_file(hf_hub_download(SEMANTIC_MODEL_NAME, "tokenizer.json"))
tokenizer.no_truncation()
tokenizer.no_padding()
CLS_ID, SEP_ID, PAD_ID = (tokenizer.token_to_id(t) for t in ("[CLS]", "[SEP]", "[PAD]"))
CHUNK_TOKENS = MAX_SEQ_LENGTH - 2  # room for the [CLS] and [SEP] tokens

_options = ort.SessionOptions()
_options.intra_op_num_threads = 1  # small server; requests already run in parallel threads
_options.enable_cpu_mem_arena = False  # give memory back after each batch
_session = ort.InferenceSession(
    hf_hub_download(SEMANTIC_MODEL_NAME, "onnx/model.onnx"), _options, providers=["CPUExecutionProvider"]
)

# How much text is embedded: job ads are mostly covered by 2 chunks; CVs get more room.
JOB_MAX_TOKENS = 2 * CHUNK_TOKENS
CV_MAX_TOKENS = 4 * CHUNK_TOKENS

# Score normalisation: each score is divided by a typical maximum observed on real searches.
# Re-calibrate these (and TIER_BINS) whenever the model or scoring changes.
HISTORICAL_MAX = {"tfidf_score": 0.1266, "sbert_similarity": 0.7822, "keyword_score": 0.5833, "elite_score": 0.9056}
SCORE_COLUMNS = list(HISTORICAL_MAX)
TIER_BINS = [0, 0.4, 0.6, 0.8, 1]
TIER_LABELS = ["Irrelevant", "Tiny maybe", "Mid match", "High match"]


def contains_term(text, term):
    """Whole-word/phrase match on preprocessed text (lowercase words separated by single spaces)."""
    return f" {term} " in f" {text} "


def filter_jobs_by_keywords(jobs_df, required_keywords, exclude_keywords):
    """Keep jobs containing all required keywords and none of the excluded ones (whole words only)."""
    if required_keywords:
        jobs_df = jobs_df[jobs_df["description"].apply(lambda d: all(contains_term(d, k) for k in required_keywords))]
    if exclude_keywords:
        jobs_df = jobs_df[~jobs_df["description"].apply(lambda d: any(contains_term(d, k) for k in exclude_keywords))]
    return jobs_df


def calculate_keyword_scores(keywords_list, job_texts):
    """Share of the user's keywords that appear (as whole words) in each job text."""
    if not keywords_list or not job_texts:
        return [0.0] * len(job_texts)
    return [sum(contains_term(text, k) for k in keywords_list) / len(keywords_list) for text in job_texts]


def calculate_tfidf_scores(cv_text, job_texts):
    """Cosine similarity between the CV and each job using TF-IDF word weights."""
    if not cv_text or not job_texts:
        return [0.0] * len(job_texts)
    documents = [cv_text] + job_texts
    # A new vectorizer per call (thread safety). Dropping words found in >80% of documents
    # only makes sense with enough documents.
    max_df = 0.8 if len(documents) > 5 else 1.0
    tfidf_matrix = TfidfVectorizer(max_df=max_df, sublinear_tf=True).fit_transform(documents)
    return cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()


def _chunks(text, max_tokens):
    """Token ids of `text`, cut into model-sized chunks, each wrapped in [CLS] ... [SEP]."""
    ids = tokenizer.encode(text, add_special_tokens=False).ids[:max_tokens]
    return [[CLS_ID, *ids[i : i + CHUNK_TOKENS], SEP_ID] for i in range(0, len(ids), CHUNK_TOKENS)]


def _embed_batch(chunks):
    """Normalised mean-pooled embedding of each chunk (what sentence-transformers computes)."""
    width = max(len(c) for c in chunks)
    input_ids = np.full((len(chunks), width), PAD_ID, dtype=np.int64)
    attention = np.zeros((len(chunks), width), dtype=np.int64)
    for row, chunk in enumerate(chunks):
        input_ids[row, : len(chunk)] = chunk
        attention[row, : len(chunk)] = 1
    inputs = {"input_ids": input_ids, "attention_mask": attention, "token_type_ids": np.zeros_like(input_ids)}
    hidden = _session.run(None, inputs)[0]
    mask = attention[:, :, None].astype(np.float32)
    pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
    return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


def embed_texts(texts, max_tokens):
    """Normalised embedding per text: the mean of its chunk embeddings, computed in batches."""
    chunks, owners = [], []
    for index, text in enumerate(texts):
        for chunk in _chunks(text or "", max_tokens):
            chunks.append(chunk)
            owners.append(index)

    embeddings = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
    if not chunks:
        return embeddings

    order = np.argsort([len(c) for c in chunks])  # similar lengths together = less padding
    chunk_vectors = np.zeros((len(chunks), EMBEDDING_DIM), dtype=np.float32)
    for start in range(0, len(order), BATCH_SIZE):
        batch_idx = order[start : start + BATCH_SIZE]
        chunk_vectors[batch_idx] = _embed_batch([chunks[i] for i in batch_idx])

    np.add.at(embeddings, np.array(owners), chunk_vectors)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return np.divide(embeddings, norms, out=embeddings, where=norms > 0)


def calculate_semantic_scores(cv_text, job_texts):
    """Cosine similarity between the meaning of the CV and of each job (sentence-transformer embeddings)."""
    if not cv_text or not job_texts:
        return [0.0] * len(job_texts)
    cv_embedding = embed_texts([cv_text], CV_MAX_TOKENS)[0]
    job_embeddings = embed_texts(job_texts, JOB_MAX_TOKENS)
    return (job_embeddings @ cv_embedding).tolist()


def _reduce_to_terms(document, terms):
    """Keep only the words and two-word phrases of `document` that are in `terms`, in order."""
    words = document.split()
    kept = []
    for i, word in enumerate(words):
        if word in terms:
            kept.append(word)
        if i + 1 < len(words) and f"{word} {words[i + 1]}" in terms:
            kept.append(f"{word} {words[i + 1]}")
    return " ".join(kept)


def calculate_elite_scores(cv_text, job_texts, top_n=100, boost_factor=1.5):
    """ "Elite keyword" similarity, inspired by Susan et al. (2024).

    Picks the terms that are frequent yet concentrated in few documents (high TF-IDF mass, low entropy),
    boosting terms that appear in the CV, then compares CV and jobs semantically using only those terms.
    """
    if not cv_text or len(job_texts) < 2:
        return [0.0] * len(job_texts)

    documents = [cv_text] + job_texts
    vectorizer = TfidfVectorizer(min_df=2, ngram_range=(1, 2))
    try:
        tfidf_matrix = vectorizer.fit_transform(documents).tocsc()
    except ValueError:  # no term appears in two documents
        return [0.0] * len(job_texts)
    feature_names = vectorizer.get_feature_names_out()

    term_weights = np.asarray(tfidf_matrix.sum(axis=0)).ravel()
    term_weights[tfidf_matrix[0].nonzero()[1]] *= boost_factor  # terms present in the CV

    # Entropy of each term's distribution over documents (kept sparse: zeros contribute nothing)
    probabilities = tfidf_matrix.multiply(1 / np.maximum(np.asarray(tfidf_matrix.sum(axis=0)), 1e-12)).tocsc()
    probabilities.data = -probabilities.data * np.log2(probabilities.data + 1e-9)
    entropy = np.asarray(probabilities.sum(axis=0)).ravel()

    ranking = term_weights / (entropy + 1e-9)
    elite_terms = set(feature_names[np.argsort(ranking)[-top_n:]])
    reduced = [_reduce_to_terms(doc, elite_terms) for doc in documents]
    return calculate_semantic_scores(reduced[0], reduced[1:])


def rank_job_descriptions(
    jobs_df, cv_text, preferred_keywords, required_keywords=None, exclude_keywords=None, max_jobs=150
):
    """Score, sort and tier jobs by how well they match the CV and keywords."""
    if jobs_df.empty or "description" not in jobs_df.columns:
        logger.warning("Job DataFrame is empty or missing descriptions. Skipping ranking.")
        return jobs_df
    if not cv_text:
        logger.warning("CV text is empty. Skipping ranking.")
        return jobs_df

    jobs_df = filter_jobs_by_keywords(jobs_df, required_keywords, exclude_keywords).copy()
    if jobs_df.empty:
        return jobs_df

    cv_language = detect_language(cv_text)
    jobs_df["tfidf_score"] = calculate_tfidf_scores(
        cv_text, remove_stopwords(jobs_df["description"].tolist(), cv_language)
    )
    jobs_df["keyword_score"] = calculate_keyword_scores(preferred_keywords, jobs_df["description"].tolist())
    if len(jobs_df) > max_jobs:  # cheap word-match pre-selection before the expensive semantic scores
        jobs_df = jobs_df.nlargest(max_jobs, ["tfidf_score", "keyword_score"]).copy()

    descriptions = jobs_df["description"].tolist()
    jobs_df["sbert_similarity"] = calculate_semantic_scores(cv_text, descriptions)
    jobs_df["elite_score"] = calculate_elite_scores(cv_text, remove_stopwords(descriptions, cv_language))
    logger.debug("Max scores: %s", jobs_df[SCORE_COLUMNS].max().to_dict())

    for column, historical_max in HISTORICAL_MAX.items():
        jobs_df[column] = jobs_df[column] / max(historical_max, jobs_df[column].max())

    # Combined score: mean of the best 3 of the 4 scores, so one weak signal can't sink a good match
    scores = np.sort(jobs_df[SCORE_COLUMNS].to_numpy(dtype=float), axis=1)
    jobs_df["combined_score"] = np.clip(scores[:, 1:].mean(axis=1), 0, 1)

    jobs_df = jobs_df.sort_values(by="combined_score", ascending=False)
    jobs_df["tier"] = pd.cut(jobs_df["combined_score"], bins=TIER_BINS, labels=TIER_LABELS, include_lowest=True)
    return jobs_df
