"""Локальный лексический поиск по чанкам."""

import argparse
from collections import Counter
from dataclasses import dataclass
from math import log1p
import re
import sys

from app.chunking import Chunk


_TOKEN = re.compile(
    r"(?<!\w)/(?:[a-z0-9_~-]+(?:\.[a-z0-9_~-]+)*/)*[a-z0-9_~-]+(?:\.[a-z0-9_~-]+)*"
    r"|(?<!\w)[a-z]+[a-z0-9]*-[0-9]+(?!\w)"
    r"|\w+",
    re.IGNORECASE,
)


def tokenize(text: str) -> list[str]:
    return [match.group().casefold() for match in _TOKEN.finditer(text)]


@dataclass(frozen=True)
class BM25Hit:
    chunk: Chunk
    score: float


class BM25Index:
    def __init__(self, chunks: list[Chunk], term_counts: list[dict[str, int]] | None = None):
        self.chunks = tuple(chunks)
        self.term_counts = ([Counter(counts) for counts in term_counts] if term_counts is not None
                            else [Counter(tokenize(chunk.text)) for chunk in self.chunks])
        self.lengths = [counts.total() for counts in self.term_counts]
        average_length = sum(self.lengths) / len(self.chunks) if self.chunks else 0
        document_frequency = Counter(term for counts in self.term_counts for term in counts)
        self.idf = {
            term: log1p((len(self.chunks) - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }
        # BM25 с k1=1.2 и b=0.75. Корпус без токенов не даёт совпадений.
        self.length_norm = [
            1.2 * (0.25 + 0.75 * length / average_length) for length in self.lengths
        ] if average_length else []

    def search(self, question: str, limit: int = 8) -> list[BM25Hit]:
        terms = dict.fromkeys(term for term in tokenize(question) if term in self.idf)
        hits = []
        for chunk, counts, norm in zip(self.chunks, self.term_counts, self.length_norm):
            score = sum(
                self.idf[term] * 2.2 * counts[term] / (counts[term] + norm)
                for term in terms if term in counts
            )
            if score > 0:
                hits.append(BM25Hit(chunk, score))
        return sorted(hits, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:max(0, limit)]


def main() -> None:
    from app.chunking import load_chunks
    from app.config import PROJECT_ROOT

    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Проверка BM25 по инструкциям «Складно» без OpenAI")
    parser.add_argument("--question", required=True)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    chunks, _, _ = load_chunks(PROJECT_ROOT / "knowledge_base")
    print(f"Токены: {tokenize(args.question)}")
    for rank, hit in enumerate(BM25Index(chunks).search(args.question, args.limit), 1):
        source = hit.chunk.metadata
        print(f"{rank}. {hit.score:.4f} | {source['source_file']} | {source['section_path']}")


if __name__ == "__main__":
    main()
