"""NMF topic models and the diagnostics used to choose the number of topics."""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import sparse
from scipy.optimize import linear_sum_assignment
from sklearn.decomposition import NMF


def fit_nmf(x: sparse.csr_matrix, k: int, seed: int, max_iter: int = 400) -> NMF:
    model = NMF(n_components=k, init="nndsvda", random_state=seed, max_iter=max_iter, tol=1e-4)
    model.fit(x)
    return model


def topic_proportions(weights: np.ndarray) -> np.ndarray:
    """Normalize NMF document weights to proportions; empty rows become uniform."""
    totals = weights.sum(axis=1, keepdims=True)
    k = weights.shape[1]
    return np.where(totals > 0, weights / np.where(totals > 0, totals, 1.0), 1.0 / k)


def top_term_indices(components: np.ndarray, n: int) -> np.ndarray:
    return np.argsort(-components, axis=1)[:, :n]


def npmi_coherence(components: np.ndarray, binary: sparse.csr_matrix, top_n: int = 10) -> float:
    """Mean normalized PMI of top-term pairs, using document co-occurrence."""
    n_docs = binary.shape[0]
    scores = []
    for top in top_term_indices(components, top_n):
        sub = binary[:, top].astype(np.float64)
        joint = (sub.T @ sub).toarray() / n_docs
        marginal = np.diag(joint)
        pair_scores = []
        for i, j in combinations(range(len(top)), 2):
            p_ij = joint[i, j]
            if p_ij <= 0:
                pair_scores.append(-1.0)
                continue
            if p_ij >= 1:
                pair_scores.append(1.0)
                continue
            pmi = np.log(p_ij / (marginal[i] * marginal[j]))
            pair_scores.append(pmi / -np.log(p_ij))
        scores.append(np.mean(pair_scores))
    return float(np.mean(scores))


def topic_diversity(components: np.ndarray, top_n: int = 15) -> float:
    top = top_term_indices(components, top_n)
    return len(np.unique(top)) / top.size


def matched_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Mean cosine similarity of topics after optimal one-to-one matching."""
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b, axis=1, keepdims=True)
    similarity = a_norm @ b_norm.T
    rows, cols = linear_sum_assignment(-similarity)
    return float(similarity[rows, cols].mean())


def stability(component_sets: list[np.ndarray]) -> float:
    pairs = list(combinations(range(len(component_sets)), 2))
    return float(
        np.mean([matched_similarity(component_sets[i], component_sets[j]) for i, j in pairs])
    )


def relative_reconstruction_error(model: NMF, x: sparse.csr_matrix) -> float:
    """||X - WH||_F / ||X||_F without materializing the dense reconstruction."""
    weights = model.transform(x)
    h = model.components_
    coo = x.tocoo()
    cross = float(np.sum(coo.data * np.einsum("ij,ij->i", weights[coo.row], h.T[coo.col])))
    x_norm_sq = float(np.sum(coo.data**2))
    recon_norm_sq = float(np.einsum("ij,ij->", weights @ (h @ h.T), weights))
    return float(np.sqrt(max(x_norm_sq - 2 * cross + recon_norm_sq, 0.0) / x_norm_sq))
