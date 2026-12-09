"""Разбор Markdown по заголовкам; без поиска и вызовов модели."""

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
import re

import tiktoken
import yaml

from app.config import PROJECT_ROOT, load_settings


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    metadata: dict


@lru_cache(maxsize=1)
def tokenizer():
    if load_settings().demo_mode:
        # Готовый словарь поставляется с индексом: без сети и записи в файловую систему.
        os.environ["TIKTOKEN_CACHE_DIR"] = str(PROJECT_ROOT / "demo_index" / "tokenizer")
    else:
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(PROJECT_ROOT / ".cache" / "tiktoken"))
    return tiktoken.get_encoding("cl100k_base")


def token_count(text: str) -> int:
    return len(tokenizer().encode(text, disallowed_special=()))


def split_section(title: str, section: str, body: str) -> list[str]:
    prefix = f"{title}\n{section}\n\n"
    if token_count(prefix + body) <= 700:
        return [prefix + body]

    # Список пунктов без пустых строк сохраняется целиком, включая исключения.
    # Семантически ненадёжный разрыв внутри такого блока не допускается.
    paragraphs = re.split(r"\n\s*\n", body)
    parts, current = [], ""
    for paragraph in paragraphs:
        if token_count(prefix + paragraph) > 700:
            raise ValueError(f"Раздел «{section}» содержит слишком большой связный блок; разделите его заголовками")
        joined = f"{current}\n\n{paragraph}" if current else paragraph
        if current and token_count(prefix + joined) > 600:
            parts.append(prefix + current)
            current = paragraph
        else:
            current = joined
    if current:
        parts.append(prefix + current)
    return parts


def parse_document(path: Path) -> tuple[list[Chunk], list[str]]:
    return parse_markdown(path.read_text(encoding="utf-8-sig"), path.name)


def read_front_matter(raw: str, filename: str) -> tuple[dict, str]:
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    front = {}
    if raw.startswith("---\n"):
        lines = raw.splitlines()
        try:
            closing = lines.index("---", 1)
        except ValueError:
            raise ValueError(f"{filename}: не закрыт блок YAML") from None
        try:
            front = yaml.safe_load("\n".join(lines[1:closing])) or {}
        except yaml.YAMLError:
            raise ValueError(f"{filename}: некорректный YAML") from None
        if not isinstance(front, dict):
            raise ValueError(f"{filename}: YAML должен содержать поля документа")
        raw = "\n".join(lines[closing + 1:])
    for key in ("title", "source", "version"):
        value = front.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{filename}: поле {key} должно быть непустой строкой в YAML")
    return front, raw


def parse_markdown(raw: str, filename: str) -> tuple[list[Chunk], list[str]]:
    front, raw = read_front_matter(raw, filename)
    warnings = []
    if str(front["source"]) != filename:
        warnings.append(f"{filename}: поле source отличается от имени файла; используется имя файла")

    title_h1 = ""
    headings: list[tuple[int, str]] = []
    intro: list[str] = []
    sections: list[tuple[str, str]] = []
    content: list[str] = []
    section = ""
    fence = ""

    def flush():
        if section and "\n".join(content).strip():
            sections.append((section, "\n".join(content).strip()))

    for line in raw.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("```", "~~~")):
            marker = stripped[0]
            if not fence:
                fence = marker
            elif fence == marker:
                fence = ""
            (content if section else intro).append(line)
            continue
        match = None if fence else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            level, heading = len(match[1]), match[2]
            if level == 1:
                if not title_h1:
                    title_h1 = heading
                else:
                    (content if section else intro).append(line)
                continue
            flush()
            content = []
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, heading))
            section = " → ".join(h for _, h in headings)
        else:
            (content if section else intro).append(line)
    flush()
    introduction = "\n".join(intro).strip()
    if sections and introduction:
        name, body = sections[0]
        sections[0] = (name, introduction + "\n\n" + body)
    if not sections:
        if introduction:
            warnings.append(f"{filename}: нет разделов; используется раздел «Общие сведения»")
            sections = [("Общие сведения", introduction)]
        else:
            warnings.append(f"{filename}: нет содержательных разделов")

    title = front["title"]
    chunks = []
    for section_path, body in sections:
        try:
            parts = split_section(title, section_path, body)
        except ValueError as error:
            raise ValueError(f"{filename}: {error}") from None
        for part_index, text in enumerate(parts):
            identity = f"{filename}\0{section_path}\0{part_index}\0{text}"
            chunks.append(Chunk(
                chunk_id=sha256(identity.encode("utf-8")).hexdigest(),
                text=text,
                metadata={
                    "document_title": title,
                    "source_file": filename,
                    "section_path": section_path,
                    "section_text": body,
                    "version": front["version"],
                    "category": str(front.get("category") or ""),
                    "updated": str(front.get("updated") or ""),
                    "part_index": part_index,
                },
            ))
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError(f"{filename}: повторяющиеся разделы с одинаковым содержимым")
    return chunks, warnings


def load_chunks(directory: Path) -> tuple[list[Chunk], int, list[str]]:
    files = sorted(directory.glob("*.md"))
    if not files:
        raise ValueError("В knowledge_base нет Markdown-документов")
    chunks, warnings = [], []
    for path in files:
        document_chunks, document_warnings = parse_document(path)
        if not document_chunks:
            raise ValueError(f"{path.name}: нет текста для индексации")
        chunks.extend(document_chunks)
        warnings.extend(document_warnings)
    if not chunks:
        raise ValueError("В документах нет содержательных разделов")
    return chunks, len(files), warnings
