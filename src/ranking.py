import hashlib
import logging
import math
import os
import re
import threading
from collections import Counter, OrderedDict

import numpy as np
import onnxruntime as ort
from huggingface_hub import constants as hf_constants
from tokenizers import Tokenizer

from config import Config

from .text import detect_language, remove_stopwords

logger = logging.getLogger(__name__)

# Embedding models, run with ONNX Runtime (no PyTorch). Pick one with the EMBEDDING_MODEL setting;
# eval/evaluate.py compares them on judged CV/job pairs (eval/README.md: none ranks better than minilm-int8, which
# is also among the fastest). Prefixes are for models trained with them; "cls" pooling takes the first token's
# output instead of the mean over all tokens, as those models were trained.
ARCTIC_QUERY = "Represent this sentence for searching relevant passages: "
EMBEDDING_MODELS = {
    "minilm": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "file": "onnx/model.onnx", "max_seq": 256},
    "minilm-int8": {"repo": "sentence-transformers/all-MiniLM-L6-v2", "file": "onnx/model_quint8_avx2.onnx", "max_seq": 256},
    "minilm-l12-int8": {"repo": "sentence-transformers/all-MiniLM-L12-v2", "file": "onnx/model_quint8_avx2.onnx",
                        "max_seq": 256},
    "bge-small-int8": {"repo": "Xenova/bge-small-en-v1.5", "file": "onnx/model_quantized.onnx", "max_seq": 512,
                       "pooling": "cls"},
    "gte-small-int8": {"repo": "Xenova/gte-small", "file": "onnx/model_quantized.onnx", "max_seq": 512},
    "e5-small-v2-int8": {"repo": "Xenova/e5-small-v2", "file": "onnx/model_quantized.onnx", "max_seq": 512,
                         "cv_prefix": "query: ", "job_prefix": "passage: "},
    "arctic-xs-int8": {"repo": "Snowflake/snowflake-arctic-embed-xs", "file": "onnx/model_quantized.onnx",
                       "max_seq": 512, "pooling": "cls", "cv_prefix": ARCTIC_QUERY},
    "arctic-s-int8": {"repo": "Snowflake/snowflake-arctic-embed-s", "file": "onnx/model_quantized.onnx",
                      "max_seq": 512, "pooling": "cls", "cv_prefix": ARCTIC_QUERY},
    "mxbai-xsmall-int8": {"repo": "mixedbread-ai/mxbai-embed-xsmall-v1", "file": "onnx/model_quantized.onnx",
                          "max_seq": 512},
    "bge-micro-int8": {"repo": "TaylorAI/bge-micro-v2", "file": "onnx/model_quantized.onnx", "max_seq": 512},
    "multilingual-minilm-int8": {"repo": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                                 "file": "onnx/model_quint8_avx2.onnx", "max_seq": 128},
    "multilingual-e5-small-int8": {"repo": "intfloat/multilingual-e5-small", "file": "onnx/model_qint8_avx512_vnni.onnx",
                                   "max_seq": 512, "cv_prefix": "query: ", "job_prefix": "passage: "},
}  # fmt: skip
# Chunks per model call. 1: the int8 model scales its numbers over the whole batch, so with several chunks per call
# a text's embedding shifted a little with whichever other ads shared its batch (cosine +-0.008 on average). One
# chunk per call makes each embedding depend on its own text only, which the embedding cache relies on. It is as
# fast as 4 (no padding; measured on the M3 and on x86) and uses the least memory (x86, ~90 jobs: 8 -> +136 MB,
# 4 -> +51 MB, 2 -> +26 MB over idle).
BATCH_SIZE = 1

# How much text is embedded (in tokens): job ads are mostly covered by ~500; CVs get more room.
JOB_MAX_TOKENS = 508
CV_MAX_TOKENS = 1016


def model_file(repo, filename):
    """Local path of a model file, downloaded from Hugging Face only if it isn't on disk yet.

    The download code costs ~16 MB of memory and checks online for updates on every start, so the
    file already downloaded at build time (render.yaml) is read straight from the local cache.
    """
    folder = os.path.join(hf_constants.HF_HUB_CACHE, "models--" + repo.replace("/", "--"))
    try:
        with open(os.path.join(folder, "refs", "main")) as ref:
            path = os.path.join(folder, "snapshots", ref.read().strip(), filename)
        if os.path.isfile(path):
            return path
    except OSError:
        pass
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename)


class EmbeddingCache:
    """The most recently used job ad embeddings, so an ad seen again is not run through the model again.

    The same ads come back often: a visitor re-running a search with other filters, another title that finds
    some of the same jobs, or another visitor searching the same city (job lists are cached for 12 hours).
    Holds at most `max_entries` vectors (about 1.8 KB each, key included) and forgets the least recently used.
    Safe to use from several threads.
    """

    def __init__(self, max_entries):
        self.max_entries = max_entries
        self._vectors = OrderedDict()  # key -> read-only float32 vector, least recently used first
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @staticmethod
    def key(text, max_tokens):
        """A short fingerprint of exactly what gets embedded."""
        return hashlib.blake2b(f"{max_tokens}\0{text}".encode(), digest_size=16).digest()

    def get(self, key):
        with self._lock:
            vector = self._vectors.get(key)
            if vector is None:
                self.misses += 1
                return None
            self._vectors.move_to_end(key)
            self.hits += 1
            return vector

    def put(self, key, vector):
        if self.max_entries <= 0:
            return
        vector = np.array(vector, dtype=np.float32)  # a private copy that nobody can change
        vector.flags.writeable = False
        with self._lock:
            self._vectors[key] = vector
            self._vectors.move_to_end(key)
            while len(self._vectors) > self.max_entries:
                self._vectors.popitem(last=False)

    def __len__(self):
        return len(self._vectors)


class Embedder:
    """Sentence embeddings (mean or first-token pooling, normalised) from an ONNX model and its tokenizer."""

    def __init__(self, repo, file, max_seq, cv_prefix="", job_prefix="", pooling="mean"):
        tokenizer = Tokenizer.from_file(model_file(repo, "tokenizer.json"))
        tokenizer.truncation = tokenizer.padding = None  # texts are cut and padded below
        self.tokenizer = tokenizer.compile()
        with_specials = self.tokenizer.encode("a", add_special_tokens=True).ids
        self.cls_id, self.sep_id = with_specials[0], with_specials[-1]
        self.pad_id = next(i for t in ("[PAD]", "<pad>") if (i := self.tokenizer.token_to_id(t)) is not None)
        self.chunk_tokens = max_seq - 2  # room for the start and end tokens
        self.cv_prefix, self.job_prefix = cv_prefix, job_prefix
        self.pooling = pooling
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1  # small server; requests already run in parallel threads
        options.enable_cpu_mem_arena = False  # give memory back after each batch
        # Don't pre-plan one memory block per input shape: our batches all differ in length, and the plans
        # cost ~30 MB more at the peak of a search (same scores, x86 test).
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(model_file(repo, file), options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.dim = self.session.get_outputs()[0].shape[-1]
        self.cache = EmbeddingCache(Config.EMBEDDING_CACHE_SIZE)  # one per model, so models never mix

    def _chunks(self, text, max_tokens):
        """Token ids of `text`, cut into model-sized chunks, each wrapped in start/end tokens."""
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids[:max_tokens]
        step = self.chunk_tokens
        return [[self.cls_id, *ids[i : i + step], self.sep_id] for i in range(0, len(ids), step)]

    def _embed_batch(self, chunks):
        """Normalised pooled embedding of each chunk (what sentence-transformers computes)."""
        width = max(len(c) for c in chunks)
        input_ids = np.full((len(chunks), width), self.pad_id, dtype=np.int64)
        attention = np.zeros((len(chunks), width), dtype=np.int64)
        for row, chunk in enumerate(chunks):
            input_ids[row, : len(chunk)] = chunk
            attention[row, : len(chunk)] = 1
        inputs = {"input_ids": input_ids, "attention_mask": attention, "token_type_ids": np.zeros_like(input_ids)}
        hidden = self.session.run(None, {k: v for k, v in inputs.items() if k in self.input_names})[0]
        if self.pooling == "cls":
            pooled = hidden[:, 0]
        else:
            mask = attention[:, :, None].astype(np.float32)
            pooled = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    def embed(self, texts, max_tokens, prefix="", cached=True):
        """Normalised embedding per text, taken from the cache when the same text was embedded recently.

        cached=False leaves the cache out entirely (for CVs: a CV is only used for its own search).
        """
        texts = [prefix + (text or "") for text in texts]
        if not cached:
            return self._embed_texts(texts, max_tokens)
        keys = [EmbeddingCache.key(text, max_tokens) for text in texts]
        found = {key: vector for key in set(keys) if (vector := self.cache.get(key)) is not None}
        missing = list(dict.fromkeys(key for key in keys if key not in found))  # each new text once
        if missing:
            text_of = dict(zip(keys, texts, strict=True))
            for key, vector in zip(missing, self._embed_texts([text_of[k] for k in missing], max_tokens), strict=True):
                self.cache.put(key, vector)
                found[key] = vector
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([found[key] for key in keys])

    def _embed_texts(self, texts, max_tokens):
        """Normalised embedding per text: the mean of its chunk embeddings, computed in batches."""
        chunks, owners = [], []
        for index, text in enumerate(texts):
            for chunk in self._chunks(text, max_tokens):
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


def cpu_summary():
    """The server's CPU and the vector instructions int8 models can use, for the startup log.

    Render does not say which CPU it runs on; this tells whether a model file built for newer instructions
    (avx512_vnni) would run faster there than the avx2 one.
    """
    try:
        with open("/proc/cpuinfo") as f:
            lines = f.read().splitlines()
    except OSError:
        return "unknown (no /proc/cpuinfo)"
    model = next((line.split(":", 1)[1].strip() for line in lines if line.startswith("model name")), "unknown")
    flags = set(next((line.split(":", 1)[1].split() for line in lines if line.startswith("flags")), []))
    vector = [f for f in ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "amx_int8") if f in flags]
    return f"{model}; {', '.join(vector) or 'no avx2'}"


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
# Search-word part = (keyword score + TITLE_WEIGHT x "a searched job title is in the ad's title") / (1 + TITLE_WEIGHT).
# A job titled with what you searched for is the strongest single sign of a match; results barely change between
# 0.25 and 1 on the evaluation set.
TITLE_WEIGHT = 0.5
# Similarities are lined up per ad language (centre_by_language) only for languages with at least this many ads
# in the search: one or two ads have no meaningful middle. 3 is on the flat part of the evaluation results
# (3-4 at batch size 4, 1-8 at batch size 1; eval/README.md).
MIN_LANGUAGE_GROUP = 3
# Tiers by rank within the search (share of results from the top): absolute scores vary too much between
# searches (languages, how detailed the CV is) to mean the same thing everywhere.
TIER_CUTS = [(0.10, "Top match"), (0.35, "Good match"), (0.70, "Worth a look"), (1.01, "Long shot")]
_ranking_slots = threading.BoundedSemaphore(Config.MAX_CONCURRENT_RANKINGS)  # caps peak memory and CPU


def contains_term(text, term):
    """Whole-word/phrase match on preprocessed text (lowercase words separated by single spaces)."""
    return f" {term} " in f" {text} "


def filter_jobs_by_keywords(jobs, required_keywords, exclude_keywords):
    """Keep jobs containing all required keywords and none of the excluded ones (whole words only)."""
    return [
        job
        for job in jobs
        if all(contains_term(job["description"], k) for k in required_keywords or [])
        and not any(contains_term(job["description"], k) for k in exclude_keywords or [])
    ]


def calculate_keyword_scores(keywords_list, job_texts):
    """Share of the user's keywords that appear (as whole words) in each job text."""
    if not keywords_list or not job_texts:
        return [0.0] * len(job_texts)
    return [sum(contains_term(text, k) for k in keywords_list) / len(keywords_list) for text in job_texts]


def calculate_title_scores(search_terms, job_titles):
    """1 for each job whose title contains one of the searched job titles (whole words), else 0."""
    if not search_terms:
        return [0.0] * len(job_titles)
    return [float(any(contains_term(title, term) for term in search_terms)) for title in job_titles]


def centre_by_language(scores, languages, min_group=MIN_LANGUAGE_GROUP):
    """Shift each language's scores so that its median matches the median of all scores.

    The model reads English far better than other languages, so ads in another language than the CV get lower
    similarity across the board, good matches included. Comparing each ad with the ads in its own language
    removes that bias and keeps the order within each language. Languages with fewer than `min_group` ads
    are left as they are.
    """
    scores = np.asarray(scores, dtype=float)
    languages = np.asarray([language or "unknown" for language in languages])
    centred = scores.copy()
    overall = np.median(scores) if len(scores) else 0.0
    for language in set(languages):
        same = languages == language
        if same.sum() >= min_group:
            centred[same] += overall - np.median(scores[same])
    return centred.tolist()


_TFIDF_WORD = re.compile(r"(?u)\b\w\w+\b")  # words of 2+ letters, as scikit-learn's TfidfVectorizer finds them


def calculate_tfidf_scores(cv_text, job_texts):
    """Cosine similarity between the CV and each job using TF-IDF word weights.

    The same numbers as scikit-learn's TfidfVectorizer(sublinear_tf=True) with cosine similarity, written out
    here because scikit-learn and SciPy would stay in memory (~65 MB) after the first large search.
    Word weight in a text = (1 + log(count)) x (1 + log((texts + 1) / (texts with the word + 1))).
    """
    if not cv_text or not job_texts:
        return [0.0] * len(job_texts)
    counts = [Counter(_TFIDF_WORD.findall(text.lower())) for text in [cv_text, *job_texts]]
    texts_with = Counter(word for text_counts in counts for word in text_counts)
    # Words in more than 80% of the texts say nothing about any of them (needs enough texts to judge)
    max_texts = 0.8 * len(counts) if len(counts) > 5 else len(counts)
    idf = {word: math.log((len(counts) + 1) / (n + 1)) + 1 for word, n in sorted(texts_with.items()) if n <= max_texts}

    def weights(text_counts):
        """Weight per word, in alphabetical order (so equal texts always get exactly equal scores)."""
        return {word: (1 + math.log(n)) * idf[word] for word, n in sorted(text_counts.items()) if word in idf}

    def norm(vector):
        return math.sqrt(sum(w * w for w in vector.values()))

    cv_weights = weights(counts[0])
    cv_norm = norm(cv_weights)
    scores = []
    for text_counts in counts[1:]:
        job_weights = weights(text_counts)
        dot = sum(w * job_weights[word] for word, w in cv_weights.items() if word in job_weights)
        scores.append(dot / (cv_norm * norm(job_weights)) if dot else 0.0)
    return scores


def calculate_semantic_scores(cv_text, job_texts):
    """Cosine similarity between the meaning of the CV and of each job (sentence-transformer embeddings)."""
    if not cv_text or not job_texts:
        return [0.0] * len(job_texts)
    embedder = get_embedder()
    # Never cached: the CV is used for its own search only (SECURITY.md)
    cv_embedding = embedder.embed([cv_text], CV_MAX_TOKENS, embedder.cv_prefix, cached=False)[0]
    job_embeddings = embedder.embed(job_texts, JOB_MAX_TOKENS, embedder.job_prefix)
    return (job_embeddings @ cv_embedding).tolist()


def best_first(scores):
    """Positions of `scores` from highest to lowest.

    Many jobs share a score (similarity is capped at 1, so close matches with the same keyword score tie),
    and the order of tied jobs moves the evaluation's numbers. This sorts exactly as the earlier pandas code
    did (NumPy's quicksort on the reversed list), so tied jobs keep the order the ranking was evaluated with.
    """
    reversed_order = np.argsort(np.asarray(scores, dtype=float)[::-1], kind="quicksort")
    return (len(scores) - 1 - reversed_order)[::-1].tolist()


def assign_tiers(scores):
    """Tier label per score, from its rank among the scores (ties share the better tier)."""
    scores = np.asarray(scores, dtype=float)
    if not len(scores):
        return []
    share = (scores[None, :] > scores[:, None]).sum(axis=1) / len(scores)  # share of results ranked above
    return [next(label for cut, label in TIER_CUTS if s < cut) for s in share]


def rank_job_descriptions(
    jobs, cv_text, preferred_keywords, required_keywords=None, exclude_keywords=None, max_jobs=150,
    search_terms=None,
):  # fmt: skip
    """Score, sort and tier jobs (dicts with a `description`) by how well they match the CV, the keywords and
    the searched job titles.

    Returns new dicts with the scores and `tier` added, best match first.
    """
    if not jobs:
        return jobs
    if not cv_text:
        logger.warning("CV text is empty. Skipping ranking.")
        return jobs

    jobs = [dict(job) for job in filter_jobs_by_keywords(jobs, required_keywords, exclude_keywords)]
    if not jobs:
        return jobs

    keyword_scores = calculate_keyword_scores(preferred_keywords, [job["description"] for job in jobs])
    for job, score in zip(jobs, keyword_scores, strict=True):
        job["keyword_score"] = score
    if len(jobs) > max_jobs:  # cheap word-match pre-selection before the expensive semantic scores
        cv_language = detect_language(cv_text)
        descriptions = remove_stopwords([job["description"] for job in jobs], cv_language)
        for job, score in zip(jobs, calculate_tfidf_scores(cv_text, descriptions), strict=True):
            job["tfidf_score"] = score
        # Best first; jobs with equal scores keep their order (as pandas' nlargest did)
        jobs = sorted(jobs, key=lambda job: (job["keyword_score"], job["tfidf_score"]), reverse=True)[:max_jobs]

    with _ranking_slots:
        similarities = calculate_semantic_scores(cv_text, [job["description"] for job in jobs])

    title_scores = calculate_title_scores(search_terms, [job.get("title") or "" for job in jobs])
    languages = [detect_language(job["description"]) for job in jobs]
    centred = centre_by_language(similarities, languages, MIN_LANGUAGE_GROUP)
    low, high = SEMANTIC_RANGE
    for job, similarity, centred_similarity, title_score in zip(jobs, similarities, centred, title_scores, strict=True):
        job["sbert_similarity"] = similarity
        job["title_score"] = title_score
        semantic = min(max((centred_similarity - low) / (high - low), 0.0), 1.0)
        keyword = min(max(job["keyword_score"], 0.0), 1.0)
        words = (keyword + TITLE_WEIGHT * title_score) / (1 + TITLE_WEIGHT)
        job["combined_score"] = (words + SEMANTIC_WEIGHT * semantic) / (1 + SEMANTIC_WEIGHT)

    jobs = [jobs[i] for i in best_first([job["combined_score"] for job in jobs])]
    for job, tier in zip(jobs, assign_tiers([job["combined_score"] for job in jobs]), strict=True):
        job["tier"] = tier
    return jobs
