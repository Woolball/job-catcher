import logging
import threading

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from config import Config

from .text import detect_language, remove_stopwords

logger = logging.getLogger(__name__)

# Embedding models, run with ONNX Runtime (no PyTorch). Pick one with the EMBEDDING_MODEL setting;
# eval/evaluate.py compares them on judged CV/job pairs. Prefixes are for models trained with them (e5).
EMBEDDING_MODELS = {
    "minilm": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "file": "onnx/model.onnx", "max_seq": 256},
    "minilm-int8": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "file": "onnx/model_quint8_avx2.onnx", "max_seq": 256},
    "multilingual-minilm-int8": {"repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                                 "file": "onnx/model_quint8_avx2.onnx", "max_seq": 128},
    "multilingual-e5-small-int8": {"repo": "intfloat/multilingual-e5-small", "file": "onnx/model_qint8_avx512_vnni.onnx",
                                   "max_seq": 512, "cv_prefix": "query: ", "job_prefix": "passage: "},
}  # fmt: skip
# Chunks per model call. Memory grows with it (x86, ~90 jobs: 8 -> +136 MB, 4 -> +51 MB, 2 -> +26 MB over idle)
# and speed barely changes. Batch size slightly changes scores (the int8 model scales numbers per batch); 4 scores
# the same as 8 on the evaluation set (eval/README.md).
BATCH_SIZE = 4

# How much text is embedded (in tokens): job ads are mostly covered by ~500; CVs get more room.
JOB_MAX_TOKENS = 508
CV_MAX_TOKENS = 1016


class Embedder:
    """Sentence embeddings (mean pooling, normalised) from an ONNX model and its tokenizer."""

    def __init__(self, repo, file, max_seq, cv_prefix="", job_prefix=""):
        self.tokenizer = Tokenizer.from_file(hf_hub_download(repo, "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        with_specials = self.tokenizer.encode("a", add_special_tokens=True).ids
        self.cls_id, self.sep_id = with_specials[0], with_specials[-1]
        self.pad_id = next(i for t in ("[PAD]", "<pad>") if (i := self.tokenizer.token_to_id(t)) is not None)
        self.chunk_tokens = max_seq - 2  # room for the start and end tokens
        self.cv_prefix, self.job_prefix = cv_prefix, job_prefix
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # small server; requests already run in parallel threads
        options.enable_cpu_mem_arena = False  # give memory back after each batch
        self.session = ort.InferenceSession(hf_hub_download(repo, file), options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.dim = self.session.get_outputs()[0].shape[-1]

    def _chunks(self, text, max_tokens):
        """Token ids of `text`, cut into model-sized chunks, each wrapped in start/end tokens."""
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids[:max_tokens]
        step = self.chunk_tokens
        return [[self.cls_id, *ids[i : i + step], self.sep_id] for i in range(0, len(ids), step)]

    def _embed_batch(self, chunks):
        """Normalised mean-pooled embedding of each chunk (what sentence-transformers computes)."""
        width = max(len(c) for c in chunks)
        input_ids = np.full((len(chunks), width), self.pad_id, dtype=np.int64)
        attention = np.zeros((len(chunks), width), dtype=np.int64)
        for row, chunk in enumerate(chunks):
            input_ids[row, : len(chunk)] = chunk
            attention[row, : len(chunk)] = 1
        inputs = {"input_ids": input_ids, "attention_mask": attention, "token_type_ids": np.zeros_like(input_ids)}
        hidden = self.session.run(None, {k: v for k, v in inputs.items() if k in self.input_names})[0]
        mask = attention[:, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    def embed(self, texts, max_tokens, prefix=""):
        """Normalised embedding per text: the mean of its chunk embeddings, computed in batches."""
        chunks, owners = [], []
        for index, text in enumerate(texts):
            for chunk in self._chunks(prefix + (text or ""), max_tokens):
                chunks.append(chunk)
                owners.append(index)

        embeddings = np.zeros((len(texts), self.dim), dtype=np.float32)
        if not chunks:
            return embeddings

        order = np.argsort([len(c) for c in chunks])  # similar lengths together = less padding
        chunk_vectors = np.zeros((len(chunks), self.dim), dtype=np.float32)
        for start in range(0, len(order), BATCH_SIZE):
            batch_idx = order[start : start + BATCH_SIZE]
            chunk_vectors[batch_idx] = self._embed_batch([chunks[i] for i in batch_idx])

        np.add.at(embeddings, np.array(owners), chunk_vectors)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return np.divide(embeddings, norms, out=embeddings, where=norms > 0)


_embedder = None
_embedder_lock = threading.Lock()


def get_embedder():
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = Embedder(**EMBEDDING_MODELS[Config.EMBEDDING_MODEL])
        return _embedder


def use_model(name):
    """Switch the embedding model (used by the evaluation)."""
    global _embedder
    with _embedder_lock:
        _embedder = Embedder(**EMBEDDING_MODELS[name])


# Combined score = (search-word match + SEMANTIC_WEIGHT x CV/ad similarity) / (1 + SEMANTIC_WEIGHT), both in 0..1.
# Chosen on the judged evaluation set (eval/README.md): CV-vs-ad word statistics (TF-IDF, "elite" keywords)
# ranked barely better than chance there and were dropped. Re-run eval/evaluate.py after changing any of this.
SEMANTIC_WEIGHT = 0.5
SEMANTIC_RANGE = (0.21, 0.58)  # 5th-95th percentile of CV/ad cosine similarity (minilm-int8), mapped to 0..1
# Tiers by rank within the search (share of results from the top): absolute scores vary too much between
# searches (languages, how detailed the CV is) to mean the same thing everywhere.
TIER_CUTS = [(0.10, "High match"), (0.35, "Mid match"), (0.70, "Tiny maybe"), (1.01, "Low match")]
_ranking_slots = threading.BoundedSemaphore(Config.MAX_CONCURRENT_RANKINGS)  # caps peak memory and CPU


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
    # Imported here: scikit-learn costs ~65 MB of memory and is only needed for very large result sets
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    documents = [cv_text] + job_texts
    # A new vectorizer per call (thread safety). Dropping words found in >80% of documents
    # only makes sense with enough documents.
    max_df = 0.8 if len(documents) > 5 else 1.0
    tfidf_matrix = TfidfVectorizer(max_df=max_df, sublinear_tf=True).fit_transform(documents)
    return cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()


def calculate_semantic_scores(cv_text, job_texts):
    """Cosine similarity between the meaning of the CV and of each job (sentence-transformer embeddings)."""
    if not cv_text or not job_texts:
        return [0.0] * len(job_texts)
    embedder = get_embedder()
    cv_embedding = embedder.embed([cv_text], CV_MAX_TOKENS, embedder.cv_prefix)[0]
    job_embeddings = embedder.embed(job_texts, JOB_MAX_TOKENS, embedder.job_prefix)
    return (job_embeddings @ cv_embedding).tolist()


def assign_tiers(scores):
    """Tier label per score, from its rank among the scores (ties share the better tier)."""
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        return []
    share = (scores[None, :] > scores[:, None]).sum(axis=1) / len(scores)  # share of results ranked above
    return [next(label for cut, label in TIER_CUTS if s < cut) for s in share]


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

    jobs_df["keyword_score"] = calculate_keyword_scores(preferred_keywords, jobs_df["description"].tolist())
    if len(jobs_df) > max_jobs:  # cheap word-match pre-selection before the expensive semantic scores
        cv_language = detect_language(cv_text)
        jobs_df["tfidf_score"] = calculate_tfidf_scores(
            cv_text, remove_stopwords(jobs_df["description"].tolist(), cv_language)
        )
        jobs_df = jobs_df.nlargest(max_jobs, ["keyword_score", "tfidf_score"]).copy()

    with _ranking_slots:
        jobs_df["sbert_similarity"] = calculate_semantic_scores(cv_text, jobs_df["description"].tolist())

    low, high = SEMANTIC_RANGE
    semantic = np.clip((jobs_df["sbert_similarity"] - low) / (high - low), 0, 1)
    keyword = np.clip(jobs_df["keyword_score"], 0, 1)
    jobs_df["combined_score"] = (keyword + SEMANTIC_WEIGHT * semantic) / (1 + SEMANTIC_WEIGHT)

    jobs_df = jobs_df.sort_values(by="combined_score", ascending=False)
    jobs_df["tier"] = assign_tiers(jobs_df["combined_score"])
    return jobs_df
