"""python -m scripts.build_demo_index — сборка поставляемого индекса из knowledge_base."""

from dataclasses import asdict
from hashlib import sha1
import json
import os
from pathlib import Path
import shutil
import sys

from openai import OpenAI

from app.bm25 import BM25Index
from app.chunking import load_chunks, tokenizer
from app.config import PROJECT_ROOT, load_settings
from app.demo import DEMO_INDEX_PATH, DemoCollection


def build_index() -> tuple[int, int]:
    settings = load_settings()
    if not settings.openai_api_key:
        raise ValueError("Не указан OPENAI_API_KEY на сервере или в локальном .env")
    chunks, documents, _ = load_chunks(PROJECT_ROOT / "knowledge_base")
    bm25 = BM25Index(chunks)
    with OpenAI(api_key=settings.openai_api_key, max_retries=0, timeout=60) as api:
        response = api.embeddings.create(model=settings.embedding_model,
                                         dimensions=settings.embedding_dimensions,
                                         input=[c.text for c in chunks], encoding_format="float")
    ordered = sorted(response.data, key=lambda row: row.index)
    if [row.index for row in ordered] != list(range(len(chunks))):
        raise ValueError("OpenAI вернул неполный набор embeddings")
    data = {"format_version": 1,
            "metadata": {"embedding_model": settings.embedding_model,
                         "embedding_dimensions": settings.embedding_dimensions, "metric": "cosine"},
            "chunks": [dict(asdict(chunk), embedding=row.embedding, bm25_terms=dict(counts))
                       for chunk, row, counts in zip(chunks, ordered, bm25.term_counts, strict=True)]}
    DemoCollection(data)  # Проверка до замены последнего успешного файла.
    serialized = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    if settings.openai_api_key in serialized:
        raise ValueError("Секрет обнаружен в данных: индекс не сохранён")
    tokenizer()
    cache_name = sha1(b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken").hexdigest()
    source = Path(os.environ["TIKTOKEN_CACHE_DIR"]) / cache_name
    destination = DEMO_INDEX_PATH.parent / "tokenizer" / cache_name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)
    temporary = DEMO_INDEX_PATH.with_suffix(".json.tmp")
    try:
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(DEMO_INDEX_PATH)
    finally:
        temporary.unlink(missing_ok=True)
    return documents, len(chunks)


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        documents, chunks = build_index()
        print(f"Демо-индекс готов: {documents} документов, {chunks} чанка, {DEMO_INDEX_PATH.stat().st_size} байт")
        return 0
    except Exception:
        # Ответы SDK и исключения транспорта не выводятся: они могут содержать лишние данные.
        print("Не удалось собрать демо-индекс. Проверьте документы, ключ, модель и доступ к OpenAI.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
