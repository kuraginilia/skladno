"""Статическая демо-коллекция: только чтение, без Chroma и сторонней БД."""

from functools import lru_cache
import json
from math import isfinite, sqrt
from pathlib import Path

from app.bm25 import BM25Index
from app.chunking import Chunk
from app.config import PROJECT_ROOT, Settings


DEMO_INDEX_PATH = PROJECT_ROOT / "demo_index" / "index.json"


def checked_vector(values, dimensions: int) -> list[float]:
    if (not isinstance(values, list) or len(values) != dimensions
            or any(type(value) not in (int, float) or not isfinite(value) for value in values)):
        raise ValueError("Демо-индекс содержит некорректный embedding")
    norm = sqrt(sum(value * value for value in values))
    if not norm:
        raise ValueError("Демо-индекс содержит нулевой embedding")
    return [value / norm for value in values]


class DemoCollection:
    def __init__(self, data: dict):
        if data.get("format_version") != 1 or not data.get("chunks"):
            raise ValueError("Неподдерживаемый или пустой демо-индекс")
        self.metadata = data["metadata"]
        dimensions = self.metadata["embedding_dimensions"]
        self.chunks = [Chunk(row["chunk_id"], row["text"], row["metadata"]) for row in data["chunks"]]
        if len({c.chunk_id for c in self.chunks}) != len(self.chunks):
            raise ValueError("В демо-индексе повторяются ID чанков")
        self.vectors = [checked_vector(row["embedding"], dimensions) for row in data["chunks"]]
        counts = [row["bm25_terms"] for row in data["chunks"]]
        if any(not isinstance(terms, dict) or any(type(n) is not int or n < 1 for n in terms.values())
               for terms in counts):
            raise ValueError("Некорректные данные BM25 в демо-индексе")
        self.bm25 = BM25Index(self.chunks, counts)

    def count(self) -> int:
        return len(self.chunks)

    def get(self, include=None) -> dict:
        return {"ids": [c.chunk_id for c in self.chunks], "documents": [c.text for c in self.chunks],
                "metadatas": [c.metadata for c in self.chunks]}

    def query(self, query_embeddings, n_results, include=None) -> dict:
        query = checked_vector(query_embeddings[0], self.metadata["embedding_dimensions"])
        ranked = sorted(
            ((1 - max(-1.0, min(1.0, sum(a * b for a, b in zip(query, vector, strict=True)))), chunk)
             for chunk, vector in zip(self.chunks, self.vectors, strict=True)),
            key=lambda row: (row[0], row[1].chunk_id),
        )[:n_results]
        return {"ids": [[c.chunk_id for _, c in ranked]], "documents": [[c.text for _, c in ranked]],
                "metadatas": [[c.metadata for _, c in ranked]], "distances": [[d for d, _ in ranked]]}


@lru_cache(maxsize=1)
def read_demo_index(path: Path) -> DemoCollection:
    try:
        return DemoCollection(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError("Не удалось прочитать демо-индекс. Пересоберите его локально") from None


def open_demo_collection(settings: Settings) -> DemoCollection:
    collection = read_demo_index(DEMO_INDEX_PATH)
    if (collection.metadata.get("embedding_model") != settings.embedding_model
            or collection.metadata.get("embedding_dimensions") != settings.embedding_dimensions
            or collection.metadata.get("metric") != "cosine"):
        raise ValueError("Параметры поиска не совпадают с демо-индексом. Пересоберите индекс")
    return collection
