"""Серверные настройки; .env в корне проекта служит локальным запасным вариантом."""

from dataclasses import dataclass, field
from pathlib import Path
import os

from dotenv import dotenv_values


PROJECT_ROOT = Path(__file__).resolve().parent.parent
COLLECTION_NAME = "skladno_knowledge"


@dataclass(frozen=True)
class Settings:
    chroma_path: Path
    openai_api_key: str = field(default="", repr=False)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = 1536
    retrieval_candidates: int = 8
    context_max_chunks: int = 6
    context_max_tokens: int = 3000
    chat_model: str = "gpt-6-luna"
    query_rewrite_model: str = "gpt-4.1-mini"
    demo_mode: bool = False


def load_settings() -> Settings:
    # Не ищем .env за пределами проекта и не изменяем окружение процесса.
    values = {**dotenv_values(PROJECT_ROOT / ".env", encoding="utf-8", interpolate=False), **os.environ}
    demo_flag = values.get("SKLADNO_DEMO_MODE", "0")
    if demo_flag not in ("0", "1"):
        raise ValueError("SKLADNO_DEMO_MODE должно быть 0 или 1")
    path = Path(values.get("CHROMA_PATH") or "data/chroma")
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    def positive_integer(name: str, default: int, maximum: int | None = None) -> int:
        try:
            result = int(values.get(name) or str(default))
            if result < 1 or (maximum is not None and result > maximum):
                raise ValueError
            return result
        except ValueError:
            limit = f" не больше {maximum}" if maximum else ""
            raise ValueError(f"{name} должно быть положительным целым числом{limit}") from None

    return Settings(
        chroma_path=path.resolve(),
        openai_api_key=(values.get("OPENAI_API_KEY") or "").strip(),
        embedding_model=(values.get("EMBEDDING_MODEL") or "text-embedding-3-small").strip(),
        embedding_dimensions=positive_integer("EMBEDDING_DIMENSIONS", 1536),
        retrieval_candidates=positive_integer("RETRIEVAL_CANDIDATES", 8, 8),
        context_max_chunks=positive_integer("CONTEXT_MAX_CHUNKS", 6, 6),
        context_max_tokens=positive_integer("CONTEXT_MAX_TOKENS", 3000, 3000),
        chat_model=(values.get("CHAT_MODEL") or "gpt-6-luna").strip(),
        query_rewrite_model=(values.get("QUERY_REWRITE_MODEL") or "gpt-4.1-mini").strip(),
        demo_mode=demo_flag == "1",
    )
