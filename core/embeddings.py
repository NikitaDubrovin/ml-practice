"""Эмбеддинги all-MiniLM-L6-v2 для ПЗ 2 и смысловой сверки ПЗ 1.

Модель загружается один раз и кэшируется в памяти. Векторы нормализуются
для быстрого косинусного поиска через скалярное произведение.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def get_model() -> SentenceTransformer:
    """Ленивая загрузка модели (singleton)."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str], batch_size: int = 64,
                normalize: bool = True) -> np.ndarray:
    """Получить эмбеддинги для списка текстов.

    Returns:
        np.ndarray формы (len(texts), 384), float32.
        Если normalize=True, векторы имеют единичную длину (косинус = dot).
    """
    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = get_model()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        normalize_embeddings=normalize,
        convert_to_numpy=True,
    )
    return np.asarray(embeddings, dtype=np.float32)


def cosine_similarity(query: np.ndarray, corpus: np.ndarray) -> np.ndarray:
    """Косинусная близость между query (384,) и corpus (N, 384).

    Для нормализованных векторов это просто скалярное произведение.
    Returns:
        np.ndarray формы (N,), float32.
    """
    if query.ndim == 1:
        query = query.reshape(1, -1)
    return (query @ corpus.T).flatten()


def search_top_k(query_vec: np.ndarray, corpus_vecs: np.ndarray,
                 k: int = 5) -> list[tuple[int, float]]:
    """Найти top-k ближайших векторов в корпусе.

    Returns:
        Список (index, score), отсортированный по убыванию score.
    """
    scores = cosine_similarity(query_vec, corpus_vecs)
    top_indices = np.argsort(scores)[::-1][:k]
    return [(int(idx), float(scores[idx])) for idx in top_indices]
