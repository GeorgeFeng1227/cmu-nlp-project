"""Tokenization, stop words, and train-only TF-IDF weighting for Q&A documents."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfTransformer

TOKEN_PATTERN = re.compile(r"[a-z][a-z]+")

CONVERSATIONAL_STOP_WORDS = frozenset(
    [
        "actually",
        "ahead",
        "analyst",
        "analysts",
        "appreciate",
        "around",
        "bit",
        "call",
        "calls",
        "color",
        "comment",
        "comments",
        "congrats",
        "congratulations",
        "couple",
        "did",
        "does",
        "doing",
        "don",
        "done",
        "dont",
        "exactly",
        "fair",
        "feel",
        "folks",
        "following",
        "follow",
        "frankly",
        "glad",
        "going",
        "good",
        "got",
        "gotten",
        "great",
        "guess",
        "guys",
        "hey",
        "hi",
        "just",
        "kind",
        "know",
        "let",
        "lot",
        "ll",
        "looking",
        "maybe",
        "mean",
        "morning",
        "afternoon",
        "evening",
        "mentioned",
        "mind",
        "obviously",
        "ok",
        "okay",
        "operator",
        "particularly",
        "pretty",
        "probably",
        "question",
        "questions",
        "quick",
        "quickly",
        "ready",
        "really",
        "right",
        "said",
        "say",
        "saying",
        "sense",
        "sort",
        "start",
        "sure",
        "talk",
        "talked",
        "talking",
        "thank",
        "thanks",
        "thing",
        "things",
        "think",
        "thinking",
        "today",
        "told",
        "touch",
        "try",
        "trying",
        "understand",
        "ve",
        "want",
        "wanted",
        "way",
        "welcome",
        "wondering",
        "yeah",
        "yes",
        "year",
        "years",
        "quarter",
        "quarters",
        "guy",
        "terms",
        "point",
        "clearly",
        "look",
        "line",
        "lines",
        "jump",
        "answer",
        "helpful",
        "hello",
        "maybe",
        "little",
        "use",
        "used",
        "lets",
        "actually",
        "able",
        "come",
        "comes",
        "coming",
        "goes",
        "thought",
    ]
)


def tokenize(text: str, stop_words: frozenset[str]) -> list[str]:
    return [t for t in TOKEN_PATTERN.findall(text.lower()) if t not in stop_words]


def speaker_name_tokens(
    speakers_json: Iterable[str],
    sample_texts: Sequence[str],
    *,
    min_calls: int = 5,
    min_capitalized_share: float = 0.9,
) -> frozenset[str]:
    """Return tokens that act as person names in the corpus.

    Candidate tokens come from speaker labels. A candidate is treated as a name only if
    it is almost always capitalized in running text, so surnames that double as finance
    words (for example "price" or "cash") are kept.
    """
    counts: Counter[str] = Counter()
    for encoded in speakers_json:
        tokens = {
            token
            for speaker in json.loads(encoded)
            for token in TOKEN_PATTERN.findall(speaker.lower())
        }
        counts.update(tokens)
    candidates = {token for token, n in counts.items() if n >= min_calls}
    upper: Counter[str] = Counter()
    lower: Counter[str] = Counter()
    for text in sample_texts:
        for word in re.findall(r"[A-Za-z][a-z]+", text):
            key = word.lower()
            if key in candidates:
                (upper if word[0].isupper() else lower)[key] += 1
    return frozenset(
        token
        for token in candidates
        if upper[token] + lower[token] == 0
        or upper[token] / (upper[token] + lower[token]) >= min_capitalized_share
    )


def build_stop_words(name_tokens: Iterable[str] = ()) -> frozenset[str]:
    return frozenset(ENGLISH_STOP_WORDS) | CONVERSATIONAL_STOP_WORDS | frozenset(name_tokens)


def count_matrix(
    texts: Sequence[str],
    stop_words: frozenset[str],
    *,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 5,
) -> tuple[sparse.csr_matrix, np.ndarray]:
    """Count unigrams and bigrams once for the full corpus.

    Only raw counts are produced here; the vocabulary that enters a model and its IDF
    weights are chosen later from training documents only (see ``TrainOnlyTfidf``).
    """
    vectorizer = CountVectorizer(
        analyzer=lambda doc: _ngrams(tokenize(doc, stop_words), ngram_range),
        min_df=min_df,
        dtype=np.int32,
    )
    counts = vectorizer.fit_transform(texts).tocsr()
    return counts, vectorizer.get_feature_names_out()


def _ngrams(tokens: list[str], ngram_range: tuple[int, int]) -> list[str]:
    low, high = ngram_range
    grams: list[str] = []
    for n in range(low, high + 1):
        grams.extend(" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
    return grams


@dataclass
class TrainOnlyTfidf:
    """TF-IDF whose vocabulary and IDF weights depend only on training rows."""

    min_df: int = 10
    max_df: float = 0.9
    max_features: int | None = 50000
    sublinear_tf: bool = True

    def fit(self, counts: sparse.csr_matrix, train_rows: np.ndarray) -> TrainOnlyTfidf:
        train = counts[train_rows]
        document_frequency = np.asarray((train > 0).sum(axis=0)).ravel()
        keep = (document_frequency >= self.min_df) & (
            document_frequency <= self.max_df * train.shape[0]
        )
        columns = np.flatnonzero(keep)
        if self.max_features is not None and len(columns) > self.max_features:
            term_frequency = np.asarray(train[:, columns].sum(axis=0)).ravel()
            order = np.argsort(-term_frequency, kind="stable")[: self.max_features]
            columns = np.sort(columns[order])
        self.columns_ = columns
        self.transformer_ = TfidfTransformer(sublinear_tf=self.sublinear_tf).fit(train[:, columns])
        return self

    def transform(self, counts: sparse.csr_matrix) -> sparse.csr_matrix:
        return self.transformer_.transform(counts[:, self.columns_]).tocsr()

    def vocabulary(self, terms: np.ndarray) -> np.ndarray:
        return terms[self.columns_]


def save_counts(path_prefix: str, counts: sparse.csr_matrix, terms: np.ndarray) -> None:
    sparse.save_npz(f"{path_prefix}_counts.npz", counts)
    pd.Series(terms).to_frame("term").to_parquet(f"{path_prefix}_terms.parquet", index=False)


def load_counts(path_prefix: str) -> tuple[sparse.csr_matrix, np.ndarray]:
    counts = sparse.load_npz(f"{path_prefix}_counts.npz").tocsr()
    terms = pd.read_parquet(f"{path_prefix}_terms.parquet")["term"].to_numpy()
    return counts, terms
