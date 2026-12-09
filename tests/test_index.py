from contextlib import redirect_stdout
from dataclasses import replace
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import COLLECTION_NAME, PROJECT_ROOT, Settings
from app.index import run
from app.knowledge import KnowledgeManager, ReplacementRequired
from app.publication import publication
from app.search import open_collection


class IndexTests(unittest.TestCase):
    def setUp(self):
        cache = PROJECT_ROOT / ".cache"
        cache.mkdir(exist_ok=True)
        self.temporary = TemporaryDirectory(prefix="index-check-", dir=cache)
        self.root = Path(self.temporary.name).resolve()
        self.assertTrue(self.root.is_relative_to(cache.resolve()))
        self.documents = self.root / "knowledge_base"
        self.documents.mkdir()
        self.settings = Settings(chroma_path=self.root / "chroma", openai_api_key="fixture", embedding_dimensions=2)
        self.db = chromadb.PersistentClient(path=str(self.settings.chroma_path),
                                           settings=ChromaSettings(anonymized_telemetry=False))

    def tearDown(self):
        self.db._system.stop()
        self.temporary.cleanup()

    def write_document(self, name, text):
        (self.documents / name).write_text(
            f"---\ntitle: Проверка\nsource: {name}\nversion: '3.2'\ncategory: Тест\nupdated: 2026-12-09\n---\n"
            f"# Проверка\n## Правило\n{text}\n", encoding="utf-8")

    def index(self, failing=False):
        with patch("app.index.load_settings", return_value=self.settings), \
             patch("app.index.PROJECT_ROOT", self.root), patch("app.index.OpenAI") as api, \
             redirect_stdout(io.StringIO()):
            create = api.return_value.__enter__.return_value.embeddings.create
            if failing:
                create.side_effect = RuntimeError("Контролируемый сбой API")
            else:
                create.side_effect = lambda **kwargs: SimpleNamespace(data=[
                    SimpleNamespace(index=i, embedding=[1.0, float(i + 1)]) for i, _ in enumerate(kwargs["input"])
                ])
            run(False)

    def collection(self):
        return self.db.get_collection(publication(self.settings)["collection"], embedding_function=None)

    def test_rebuild_updates_and_removes_documents_without_duplicates(self):
        self.write_document("a.md", "Исходное правило.")
        self.write_document("b.md", "Удаляемое правило.")
        self.index()
        original = set(self.collection().get()["ids"])
        self.assertEqual(self.collection().count(), 2)
        self.index()
        self.assertEqual(set(self.collection().get()["ids"]), original)
        self.write_document("a.md", "Новая редакция правила.")
        (self.documents / "b.md").unlink()
        self.assertEqual(self.collection().count(), 2, "Файлы не должны обновлять индекс автоматически")
        self.index()
        result = self.collection().get(include=["documents", "metadatas"])
        self.assertEqual(len(result["ids"]), 1)
        self.assertFalse(set(result["ids"]) & original)
        self.assertIn("Новая редакция", result["documents"][0])
        self.assertEqual(result["metadatas"][0]["source_file"], "a.md")
        self.assertEqual(result["metadatas"][0]["version"], "3.2")

    def test_failed_embedding_keeps_published_collection_and_raises(self):
        self.write_document("a.md", "Правило.")
        self.index()
        with self.assertRaises(RuntimeError):
            self.index(failing=True)
        self.assertEqual(self.collection().count(), 1)
        from app.main import health
        with patch("app.main.settings", self.settings):
            self.assertTrue(health()["knowledge_base_ready"])

    def test_upload_publish_failure_retry_and_replacement(self):
        manager = KnowledgeManager()
        self.write_document("a.md", "Исходное правило.")
        self.index()
        original = open_collection(self.settings)
        before = publication(self.settings)
        raw = "---\ntitle: Проверочная инструкция\nsource: extra.md\nversion: '1'\n---\n## Правило\nНовый ответ."
        with patch("app.publication.PROJECT_ROOT", self.root), patch("app.index.OpenAI") as api:
            create = api.return_value.__enter__.return_value.embeddings.create
            with self.assertRaisesRegex(ValueError, "допустимое имя"):
                manager.stage(self.settings, "../extra.md", None, raw.encode())
            with self.assertRaisesRegex(ValueError, "UTF-8"):
                manager.stage(self.settings, "extra.md", None, b"\xff")
            with self.assertRaises(ReplacementRequired):
                manager.stage(self.settings, "A.md", None, raw.encode())
            details = manager.stage(self.settings, "extra.md", None, raw.encode())
            self.assertEqual(details["version"], "1")
            pending = manager.pending(self.settings, before)
            create.side_effect = RuntimeError("Искусственный сбой")
            with patch("app.knowledge.Thread") as thread:
                self.assertEqual(manager.start(self.settings)["status"], "running")
                with self.assertRaisesRegex(ValueError, "уже выполняется"):
                    manager.start(self.settings)
                thread.return_value.start.assert_called_once()
            job = thread.call_args.kwargs
            job["target"](*job["args"])
            self.assertEqual(manager.status(self.settings)["status"], "failed")
            self.assertEqual(publication(self.settings), before)
            self.assertEqual(KnowledgeManager().status(self.settings)["pending"], details)

            def embeddings(**kwargs):
                self.assertEqual(open_collection(self.settings).name, before["collection"])
                return SimpleNamespace(data=[
                    SimpleNamespace(index=i, embedding=[1.0, float(i + 1)]) for i, _ in enumerate(kwargs["input"])
                ])

            create.side_effect = embeddings
            manager.build(self.settings, before, pending)
            after = publication(self.settings)
            self.assertNotEqual(after, before)
            self.assertEqual(original.count(), 1)
            added = open_collection(self.settings)
            self.assertEqual(added.count(), 2)
            self.assertIsNone(KnowledgeManager().status(self.settings)["pending"])
            self.assertIn("extra.md", KnowledgeManager().status(self.settings)["documents"])

            details = manager.stage(self.settings, "other.md", "extra.md",
                                    raw.replace("'1'", "'2'").replace("Новый ответ.", "Обновлённый ответ.").encode())
            self.assertEqual(details["filename"], "extra.md")
            self.assertEqual(details["version"], "2")
            before = after
            manager.build(self.settings, after, manager.pending(self.settings, after))
            self.assertEqual(manager.status(self.settings)["status"], "completed")
            records = open_collection(self.settings).get(where={"source_file": "extra.md"})
            self.assertEqual(records["metadatas"][0]["version"], "2")
            self.assertIn("Обновлённый ответ", records["documents"][0])
            self.assertEqual(added.get(where={"source_file": "extra.md"})["metadatas"][0]["version"], "1")

    def test_source_match_merges_legacy_duplicate_then_removes_document(self):
        manager = KnowledgeManager()
        self.write_document("base.md", "Исходное правило.")
        raw = "---\ntitle: Проверка\nsource: extra.md\nversion: '1.0'\n---\n## Срок хранения\n19 дней."
        (self.documents / "extra.md").write_text(raw, encoding="utf-8")
        (self.documents / "extra_11.md").write_text(
            raw.replace("1.0", "1.1").replace("19", "23"), encoding="utf-8",
        )
        self.index()
        before = publication(self.settings)
        with patch("app.publication.PROJECT_ROOT", self.root), patch("app.index.OpenAI") as api:
            create = api.return_value.__enter__.return_value.embeddings.create
            create.side_effect = lambda **kwargs: SimpleNamespace(data=[
                SimpleNamespace(index=i, embedding=[1.0, float(i + 1)]) for i, _ in enumerate(kwargs["input"])
            ])
            replacement = (self.documents / "extra_11.md").read_bytes()
            with self.assertRaises(ReplacementRequired) as proposed:
                manager.stage(self.settings, "renamed.md", None, replacement)
            self.assertEqual(proposed.exception.filename, "extra.md")
            self.assertIsNone(manager.pending(self.settings, before))
            self.assertEqual(manager.stage_removal(self.settings, "extra.md")["duplicates"], ["extra_11.md"])
            details = manager.stage(self.settings, "renamed.md", "extra.md", replacement)
            self.assertEqual(details["duplicates"], ["extra_11.md"])
            manager.build(self.settings, before, manager.pending(self.settings, before))
            after = publication(self.settings)
            records = open_collection(self.settings).get()
            self.assertEqual({m["source_file"] for m in records["metadatas"]}, {"base.md", "extra.md"})
            versions = [m["version"] for m in records["metadatas"] if m["source_file"] == "extra.md"]
            self.assertEqual(versions, ["1.1"])

            manager.stage_removal(self.settings, "extra.md")
            self.assertEqual(open_collection(self.settings).count(), 2)
            manager.build(self.settings, after, manager.pending(self.settings, after))
            self.assertEqual(manager.status(self.settings)["documents"], ["base.md"])
            self.assertEqual(open_collection(self.settings).count(), 1)

            after = publication(self.settings)
            manager.stage_removal(self.settings, "base.md")
            manager.build(self.settings, after, manager.pending(self.settings, after))
            self.assertEqual(manager.status(self.settings)["documents"], [])
            self.assertEqual(self.collection().count(), 0)

    def test_missing_key_does_not_destroy_existing_collection(self):
        self.write_document("a.md", "Правило.")
        self.index()
        with patch("app.index.load_settings", return_value=replace(self.settings, openai_api_key="")), \
             patch("app.index.OpenAI") as api:
            with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
                run(False)
            api.assert_not_called()
        self.assertEqual(self.collection().count(), 1)

    def test_api_empty_collection_returns_500_without_any_openai_calls(self):
        from fastapi.testclient import TestClient
        from app.main import app
        with patch("app.answers.load_settings", return_value=self.settings), \
             patch("app.search.OpenAI") as embeddings, patch("app.answers.OpenAI") as llm:
            client = TestClient(app)
            for create_empty in (False, True):
                if create_empty:
                    self.db.create_collection(COLLECTION_NAME, embedding_function=None)
                response = client.post("/api/ask", json={"question": "Есть ли занятия?"})
                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.json()["message"], "База знаний пуста. Запустите индексацию")
            embeddings.assert_not_called()
            llm.assert_not_called()


if __name__ == "__main__":
    unittest.main()
