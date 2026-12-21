"""Logika pencarian dan relevance feedback, dipisahkan dari tampilan agar mudah dites."""
import numpy as np


def rank(query, embeddings, pids, query_idx, judged=()):
    """Indeks koleksi dari yang paling mirip dengan `query`.

    Citra pasien yang sama dengan kueri dikeluarkan (seperti pada evaluasi),
    begitu juga citra yang sudah dinilai (koleksi sisa).
    """
    scores = embeddings @ query
    scores[pids == pids[query_idx]] = -np.inf
    scores[list(judged)] = -np.inf
    order = np.argsort(-scores, kind="stable")
    return order[np.isfinite(scores[order])]


def rocchio(query0, embeddings, relevant, non_relevant, alpha, beta, gamma):
    """Kueri baru = alpha*q0 + beta*rata-rata relevan - gamma*rata-rata tidak relevan, lalu dinormalisasi L2."""
    query = alpha * query0
    if relevant:
        query = query + beta * embeddings[relevant].mean(axis=0)
    if non_relevant:
        query = query - gamma * embeddings[non_relevant].mean(axis=0)
    return query / (np.linalg.norm(query) + 1e-12)


def precision_at_k(labels_top, query_label):
    return float(np.mean(labels_top == query_label)) if len(labels_top) else 0.0
