"""Offline model boundary for tests that need the real disk-backed indexes."""

import re

import numpy as np
import pytest


@pytest.fixture
def offline_indexes(monkeypatch):
    class Model:
        def encode(self, texts, **kwargs):
            # Synthetic passages may request an explicit ranking, with "rank0" first.
            rows = []
            for text in texts:
                match = re.search(r"\brank(\d+)\b", text)
                rank = int(match[1]) if match else 0
                vector = np.array([1.0, rank], dtype="float32")
                rows.append(vector / np.linalg.norm(vector))
            return np.stack(rows)

    monkeypatch.setattr("retrieval.dense_index.get_model", lambda *_: Model())
