"""Переключение опубликованной версии базы знаний."""

import json
from pathlib import Path
from uuid import uuid4

from app.config import COLLECTION_NAME, PROJECT_ROOT, Settings


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def publication(settings: Settings) -> dict:
    pointer = settings.chroma_path / "active.json"
    try:
        return json.loads(pointer.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"collection": COLLECTION_NAME}


def document_directory(settings: Settings, active: dict, initial: Path | None = None) -> Path:
    if "upload_id" in active:
        return settings.chroma_path / "documents" / active["collection"]
    return initial if initial is not None else PROJECT_ROOT / "knowledge_base"
