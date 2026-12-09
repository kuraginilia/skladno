"""Сборка и публикация локальной коллекции."""

import argparse
from pathlib import Path
import sys
from uuid import uuid4

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from app.bm25 import BM25Index
from app.chunking import Chunk, parse_markdown
from app.config import PROJECT_ROOT, Settings, load_settings
from app.publication import document_directory, publication, write_json


def show_collection(collection) -> None:
    print(f"Чанков в Chroma: {collection.count()}")
    print(f"Параметры коллекции: {collection.metadata}")
    records = collection.get(include=["documents", "metadatas"])
    print(f"Документов в Chroma: {len({item['source_file'] for item in records['metadatas']})}")
    rows = sorted(zip(records["ids"], records["documents"], records["metadatas"]),
                  key=lambda row: (row[2]["source_file"], row[2]["section_path"], row[2]["part_index"]))
    if not rows:
        return
    examples = sorted({0, len(rows) // 2, len(rows) - 1})
    for number, position in enumerate(examples, 1):
        chunk_id, text, metadata = rows[position]
        print(f"\nПример {number}: {chunk_id}")
        print(f"Документ: {metadata['document_title']}")
        print(f"Раздел: {metadata['section_path']}")
        print(f"Файл: {metadata['source_file']}; версия: {metadata['version']}")
        print(f"Текст: {text[:350]}{'…' if len(text) > 350 else ''}")


def run(inspect_only: bool) -> None:
    settings = load_settings()
    if inspect_only:
        if not (settings.chroma_path / "chroma.sqlite3").is_file():
            raise ValueError("База знаний пуста. Запустите индексацию")
        client = chromadb.PersistentClient(path=str(settings.chroma_path),
                                         settings=ChromaSettings(anonymized_telemetry=False))
        try:
            collection = client.get_collection(publication(settings)["collection"], embedding_function=None)
        except NotFoundError:
            raise ValueError("База знаний пуста. Запустите индексацию") from None
        show_collection(collection)
        return

    active = publication(settings)
    directory = document_directory(settings, active, PROJECT_ROOT / "knowledge_base")
    files = read_documents(directory)
    collection = publish_documents(settings, files, active.get("upload_id"), print)
    print("Индексация завершена успешно.")
    show_collection(collection)


def read_documents(directory: Path) -> dict[str, str]:
    return {path.name: path.read_text(encoding="utf-8-sig")
            for path in sorted(directory.glob("*.md")) if path.is_file()}


def publish_documents(settings: Settings, files: dict[str, str], upload_id=None, progress=print, *, allow_empty=False):
    if files and not settings.openai_api_key:
        raise ValueError("Не указан OPENAI_API_KEY в локальном .env")
    if not files and not allow_empty:
        raise ValueError("В базе знаний нет Markdown-документов")
    chunks = []
    for filename, raw in files.items():
        parsed, _ = parse_markdown(raw, filename)
        if not parsed:
            raise ValueError(f"{filename}: нет текста для индексации")
        chunks.extend(parsed)
    progress(f"Документов: {len(files)}. Подготовлено чанков: {len(chunks)}.")
    name = f"skladno_{uuid4().hex}"
    client = chromadb.PersistentClient(path=str(settings.chroma_path),
                                     settings=ChromaSettings(anonymized_telemetry=False))
    collection = client.create_collection(
        name,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": settings.embedding_model,
                  "embedding_dimensions": settings.embedding_dimensions,
                  "metric": "cosine"},
    )
    active = {"collection": name}
    snapshot = settings.chroma_path / "documents" / name
    try:
        if chunks:
            fill_collection(settings, collection, chunks, progress)
        if upload_id is not None:
            snapshot.mkdir(parents=True)
            for filename, raw in files.items():
                (snapshot / filename).write_text(raw, encoding="utf-8")
            active["upload_id"] = upload_id
        write_json(settings.chroma_path / "active.json", active)
    except Exception:
        try:
            client.delete_collection(name)
        except Exception:
            pass
        try:
            if snapshot.is_dir():
                for filename in files:
                    (snapshot / filename).unlink(missing_ok=True)
                snapshot.rmdir()
        except OSError:
            pass
        raise
    return collection


def fill_collection(settings, collection, chunks, progress):
    with OpenAI(api_key=settings.openai_api_key, max_retries=0, timeout=45) as api:
        for offset in range(0, len(chunks), 64):
            batch = chunks[offset:offset + 64]
            response = api.embeddings.create(
                model=settings.embedding_model,
                dimensions=settings.embedding_dimensions,
                input=[chunk.text for chunk in batch],
                encoding_format="float",
            )
            items = sorted(response.data, key=lambda item: item.index)
            if ([item.index for item in items] != list(range(len(batch)))
                    or any(len(item.embedding) != settings.embedding_dimensions for item in items)):
                raise ValueError("OpenAI вернул неполный или несовместимый набор embeddings")
            collection.add(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[chunk.metadata for chunk in batch],
                embeddings=[item.embedding for item in items],
            )
            progress(f"Векторный индекс: {offset + len(batch)} из {len(chunks)} чанков.")
    progress("Проверяем векторный индекс и BM25.")
    rows = collection.get(include=["documents", "metadatas"])
    indexed = [Chunk(*row) for row in zip(rows["ids"], rows["documents"], rows["metadatas"], strict=True)]
    bm25 = BM25Index(indexed)
    expected = {chunk.chunk_id: chunk for chunk in chunks}
    if len(bm25.chunks) != len(chunks) or {chunk.chunk_id: chunk for chunk in bm25.chunks} != expected:
        raise ValueError("Чанки в индексах не совпали с подготовленными")


def main() -> int:
    # Стабильный русский вывод в PowerShell и при перенаправлении в файл.
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Индексация базы знаний «Складно»")
    parser.add_argument("--inspect", action="store_true", help="Показать сохранённые чанки без OpenAI и переиндексации")
    args = parser.parse_args()
    try:
        run(args.inspect)
        return 0
    except APITimeoutError:
        message = "Истекло время ожидания OpenAI. Повторите индексацию"
    except APIConnectionError:
        message = "Не удалось подключиться к OpenAI. Проверьте сеть и повторите индексацию"
    except APIStatusError as error:
        message = f"OpenAI отклонил запрос (HTTP {error.status_code}). Проверьте доступ, ключ и лимиты; повторите индексацию"
    except ValueError as error:
        message = str(error)
    except Exception:
        # Не печатаем исключение SDK или traceback: там могут быть чувствительные данные.
        message = "Не удалось выполнить индексацию. Проверьте файлы, настройки и доступ к Chroma; повторите команду"
    print(f"Ошибка: {message}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
