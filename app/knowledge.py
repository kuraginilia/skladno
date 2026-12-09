"""Подготовка загруженного Markdown и фоновая переиндексация."""

import json
from pathlib import PureWindowsPath
import re
from threading import Lock, Thread
from uuid import uuid4

from openai import APIConnectionError, APIStatusError, APITimeoutError

from app.chunking import parse_markdown, read_front_matter
from app.config import Settings
from app.index import publish_documents, read_documents
from app.publication import document_directory, publication, write_json


MAX_UPLOAD_BYTES = 1024 * 1024


def valid_filename(name: str) -> bool:
    return bool(re.fullmatch(r"[\w-][\w .-]{0,119}\.md", name)) and not PureWindowsPath(name).is_reserved()


def document_sources(files: dict[str, str]) -> dict[str, str]:
    return {name: read_front_matter(text, name)[0]["source"].strip().casefold()
            for name, text in files.items()}


class ReplacementRequired(ValueError):
    def __init__(self, filename: str):
        self.filename = filename
        super().__init__(f"Эта инструкция уже опубликована как «{filename}». Подтвердите замену.")


class KnowledgeManager:
    def __init__(self):
        self.lock = Lock()
        self.job = {"status": "idle", "message": ""}

    def pending(self, settings: Settings, active: dict) -> dict | None:
        try:
            path = settings.chroma_path / "pending.json"
            upload = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        return upload if upload["id"] != active.get("upload_id") else None

    def status(self, settings: Settings) -> dict:
        with self.lock:
            active = publication(settings)
            pending = self.pending(settings, active)
            documents = document_directory(settings, active)
            return {
                **self.job,
                "documents": sorted(path.name for path in documents.glob("*.md") if path.is_file()),
                "pending": pending["details"] if pending else None,
            }

    def stage(self, settings: Settings, filename: str, replacement: str | None, data: bytes) -> dict:
        if not valid_filename(filename) or (replacement is not None and not valid_filename(replacement)):
            raise ValueError("Укажите допустимое имя файла с расширением .md.")
        if not data or len(data) > MAX_UPLOAD_BYTES:
            raise ValueError("Загрузите непустой Markdown-файл размером до 1 МБ.")
        try:
            raw = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            raise ValueError("Сохраните Markdown-файл в кодировке UTF-8.") from None
        if "\0" in raw:
            raise ValueError("Markdown-файл содержит недопустимые символы.")
        with self.lock:
            self.require_idle()
            active = publication(settings)
            files = read_documents(document_directory(settings, active))
            names = {name.casefold(): name for name in files}
            sources = document_sources(files)
            source = read_front_matter(raw, filename)[0]["source"].strip().casefold()
            matched = {name for name, declared in sources.items() if declared == source}
            for key in (filename.casefold(), source):
                if key in names:
                    matched.add(names[key])
            if len({sources[name] for name in matched}) > 1:
                raise ValueError("Имя файла и поле source совпадают с разными инструкциями. Проверьте Markdown.")
            if replacement is not None and replacement not in files:
                raise ValueError("Выбранная инструкция для замены не найдена.")
            if replacement is not None and matched and replacement not in matched:
                raise ValueError("Файл относится к другой опубликованной инструкции. Проверьте имя и поле source.")
            if replacement is None and matched:
                canonical = names.get(sources[min(matched)])
                raise ReplacementRequired(canonical if canonical in matched else min(matched))

            target = replacement or filename
            duplicates = []
            if replacement is not None:
                aliases = {name for name, declared in sources.items() if declared == sources[replacement]}
                canonical = names.get(sources[replacement])
                if canonical in aliases:
                    target = canonical
                duplicates = sorted(aliases - {target})
            chunks, warnings = parse_markdown(raw, target)
            if not chunks:
                raise ValueError("В документе нет текста для индексации.")
            metadata = chunks[0].metadata
            details = {"filename": target, "title": metadata["document_title"],
                       "version": metadata["version"], "warnings": warnings,
                       "operation": "replace" if replacement else "add", "duplicates": duplicates}
            self.save_pending(settings, details, text=raw, remove=duplicates)
            return details

    def stage_removal(self, settings: Settings, filename: str) -> dict:
        with self.lock:
            self.require_idle()
            files = read_documents(document_directory(settings, publication(settings)))
            if filename not in files:
                raise ValueError("Инструкция для удаления не найдена.")
            sources = document_sources(files)
            duplicates = sorted(name for name, source in sources.items()
                                if name != filename and source == sources[filename])
            details = {"filename": filename, "operation": "remove", "duplicates": duplicates}
            self.save_pending(settings, details, remove=[filename, *duplicates])
            return details

    def save_pending(self, settings: Settings, details: dict, **change) -> None:
        write_json(settings.chroma_path / "pending.json",
                   {"id": uuid4().hex, "details": details, **change})
        self.job = {"status": "idle", "message": "Изменение подготовлено. Запустите переиндексацию."}

    def require_idle(self) -> None:
        if self.job["status"] == "running":
            raise ValueError("Переиндексация уже выполняется.")

    def start(self, settings: Settings) -> dict:
        with self.lock:
            self.require_idle()
            active = publication(settings)
            pending = self.pending(settings, active)
            self.job = {"status": "running", "message": "Готовим документы…"}
            try:
                Thread(target=self.build, args=(settings, active, pending), daemon=True).start()
            except RuntimeError:
                self.job = {"status": "failed", "message": "Не удалось запустить переиндексацию. Повторите попытку."}
                raise
            return dict(self.job)

    def set_job(self, status: str, message: str) -> None:
        with self.lock:
            self.job = {"status": status, "message": message}

    def build(self, settings: Settings, active: dict, pending: dict | None) -> None:
        try:
            files = read_documents(document_directory(settings, active))
            upload_id = active.get("upload_id")
            if pending:
                for filename in pending.get("remove", []):
                    files.pop(filename, None)
                if "text" in pending:
                    files[pending["details"]["filename"]] = pending["text"]
                upload_id = pending["id"]
            removing = bool(pending and pending["details"].get("operation") == "remove")
            publish_documents(settings, files, upload_id, lambda message: self.set_job("running", message),
                              allow_empty=removing)
        except APITimeoutError:
            message = "Истекло время ожидания OpenAI. Повторите переиндексацию."
        except APIConnectionError:
            message = "Не удалось подключиться к OpenAI. Проверьте сеть и повторите переиндексацию."
        except APIStatusError as error:
            message = f"OpenAI отклонил запрос (HTTP {error.status_code}). Проверьте доступ и лимиты."
        except ValueError as error:
            message = str(error)
        except Exception:
            message = "Не удалось собрать индекс. Проверьте доступ к локальному хранилищу и повторите попытку."
        else:
            self.set_job("completed", f"База опубликована. Документов: {len(files)}.")
            return
        self.set_job("failed", message)
