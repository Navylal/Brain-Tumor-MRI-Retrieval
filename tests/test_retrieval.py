import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from retrieval import precision_at_k, rank, rocchio


@pytest.fixture
def collection():
    # 6 citra, 3 pasien (A, B, C). Citra 0 adalah kueri milik pasien A.
    embeddings = np.array([[1, 0], [0.9, 0.1], [0.8, 0.2], [0, 1], [0.1, 0.9], [0.5, 0.5]], dtype=float)
    embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)
    pids = np.array(["A", "A", "B", "B", "C", "C"])
    return embeddings, pids


def test_rank_skips_same_patient(collection):
    embeddings, pids = collection
    order = rank(embeddings[0], embeddings, pids, 0)
    assert 0 not in order and 1 not in order


def test_rank_orders_by_similarity(collection):
    embeddings, pids = collection
    order = rank(embeddings[0], embeddings, pids, 0)
    assert order[0] == 2


def test_rank_skips_judged(collection):
    embeddings, pids = collection
    order = rank(embeddings[0], embeddings, pids, 0, judged=[2])
    assert 2 not in order


def test_rocchio_without_feedback_returns_unit_query(collection):
    embeddings, _ = collection
    query = rocchio(embeddings[0], embeddings, [], [], 1.0, 0.75, 0.15)
    assert np.isclose(np.linalg.norm(query), 1.0)
    assert np.allclose(query, embeddings[0])


def test_rocchio_moves_toward_relevant_and_away_from_non_relevant(collection):
    embeddings, _ = collection
    query0 = embeddings[0]
    query = rocchio(query0, embeddings, relevant=[4], non_relevant=[2], alpha=1.0, beta=1.0, gamma=0.5)
    assert query @ embeddings[4] > query0 @ embeddings[4]
    assert query @ embeddings[2] < query0 @ embeddings[2]


def test_precision_at_k():
    assert precision_at_k(np.array([1, 1, 0, 2]), 1) == 0.5
    assert precision_at_k(np.array([]), 1) == 0.0
