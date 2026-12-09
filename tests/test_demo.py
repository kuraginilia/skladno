"""Демо-поиск и HTTP-контракт с заглушками OpenAI."""

from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.answers import ModelAnswer, answer_question
from app.bm25 import BM25Index
from app.config import PROJECT_ROOT, Settings, load_settings
from app.demo import DEMO_INDEX_PATH, DemoCollection, open_demo_collection, read_demo_index
from app.main import app
from app.search import search
from scripts.build_demo_index import build_index


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(chroma_path=Path("unused"), openai_api_key="fixture", demo_mode=True,
                                 embedding_dimensions=2)
        self.data = {"format_version": 1,
                     "metadata": {"embedding_model": "text-embedding-3-small",
                                  "embedding_dimensions": 2, "metric": "cosine"},
                     "chunks": [{"chunk_id": "api", "text": "API-429: 60 запросов в минуту.",
                                 "metadata": {"document_title": "API и SDK", "source_file": "07_api.md",
                                              "section_path": "Лимиты запросов", "version": "2.1",
                                              "section_text": "API-429: 60 запросов в минуту."},
                                 "embedding": [2.0, 0.0],
                                 "bm25_terms": {"api-429": 1, "60": 1, "запросов": 1, "в": 1, "минуту": 1}}]}
        self.collection = DemoCollection(self.data)

    def test_environment_overrides_dotenv_including_empty_value(self):
        with patch("app.config.dotenv_values", return_value={"OPENAI_API_KEY": "fixture", "CHAT_MODEL": "file"}), \
             patch.dict(os.environ, {"OPENAI_API_KEY": "", "CHAT_MODEL": "server", "SKLADNO_DEMO_MODE": "1"}):
            settings = load_settings()
            self.assertEqual(settings.openai_api_key, "")
            self.assertEqual(settings.chat_model, "server")
            self.assertTrue(settings.demo_mode)
        with patch.dict(os.environ, {"SKLADNO_DEMO_MODE": "wrong"}):
            with self.assertRaisesRegex(ValueError, "SKLADNO_DEMO_MODE"):
                load_settings()

    def test_demo_search_returns_context_and_answer_sources_without_rewrite(self):
        with patch("app.demo.open_demo_collection", return_value=self.collection), \
             patch("app.search.OpenAI") as api, patch("app.search.rewrite_query") as rewrite:
            client = api.return_value.__enter__.return_value
            client.embeddings.create.return_value = SimpleNamespace(
                data=[SimpleNamespace(index=0, embedding=[5.0, 0.0])])
            result = search("Что значит API-429?", self.settings)
            rewrite.assert_not_called()
            client.responses.create.assert_not_called()
            client.embeddings.create.assert_called_once()
            self.assertEqual(client.embeddings.create.call_args.kwargs["input"], ["Что значит API-429?"])
            self.assertEqual(result.context_ids, ["api"])
            self.assertEqual(result.context[0].vector_rank, 1)
            self.assertEqual(result.context[0].bm25_rank, 1)
            self.assertAlmostEqual(result.context[0].similarity, 1.0)
            with patch("app.answers.OpenAI") as llm:
                llm.return_value.__enter__.return_value.responses.parse.return_value = SimpleNamespace(
                    status="completed", output_parsed=ModelAnswer(status="answered", answer="60 запросов в минуту.",
                                                                  used_chunk_ids=["api"]))
                payload = answer_question("Что значит API-429?", True, self.settings)
            source = payload["sources"][0]
            self.assertEqual(source["source_file"], "07_api.md")
            self.assertEqual(source["version"], "2.1")
            self.assertEqual(source["section_text"], self.data["chunks"][0]["metadata"]["section_text"])

    def test_cosine_ranking_and_ties_are_stable(self):
        row = dict(self.data["chunks"][0], chunk_id="other", embedding=[0.0, 3.0])
        self.data["chunks"].append(row)
        collection = DemoCollection(self.data)
        self.assertEqual(collection.query([[0, 7]], 2)["ids"][0], ["other", "api"])
        self.assertEqual(collection.query([[1, 1]], 2)["ids"][0], ["api", "other"])

    def test_admin_endpoints_forbidden_before_parsing_or_chroma_access(self):
        with patch("app.main.settings", self.settings), patch("app.main.knowledge") as knowledge:
            client = TestClient(app)
            for path in ("upload", "remove", "reindex"):
                response = client.post("/api/knowledge/" + path, content=b"invalid body")
                self.assertEqual(response.status_code, 403)
                self.assertIn("только для чтения", response.json()["message"])
            self.assertEqual(knowledge.mock_calls, [])

    def test_demo_page_health_and_read_only_status(self):
        with patch("app.main.settings", self.settings), \
             patch("app.demo.open_demo_collection", return_value=self.collection):
            client = TestClient(app)
            page = client.get("/")
            self.assertIn("Демо-версия: база инструкций только для чтения", page.text)
            self.assertNotIn('id="document-form"', page.text)
            self.assertIn('data-demo-mode="true"', page.text)
            health = client.get("/api/health").json()
            self.assertTrue(health["knowledge_base_ready"])
            self.assertEqual(health["chunk_count"], 1)
            self.assertEqual(client.get("/api/knowledge").json()["status"], "read_only")
            for name in ("chat.css", "chat.js", "knowledge.js"):
                self.assertEqual(client.get("/static/" + name).status_code, 200)

    def test_local_page_keeps_admin_controls(self):
        with patch("app.main.settings", replace(self.settings, demo_mode=False)):
            page = TestClient(app).get("/").text
            self.assertIn('id="document-form"', page)
            self.assertNotIn('data-demo-mode="true"', page)

    def test_invalid_or_incompatible_index_fails_before_openai(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            path.write_text("broken", encoding="utf-8")
            with patch("app.demo.DEMO_INDEX_PATH", path), patch("app.search.OpenAI") as api:
                with self.assertRaisesRegex(ValueError, "демо-индекс"):
                    search("Вопрос", self.settings)
                api.assert_not_called()
        with patch("app.demo.read_demo_index", return_value=self.collection):
            with self.assertRaisesRegex(ValueError, "не совпадают"):
                open_demo_collection(replace(self.settings, embedding_dimensions=3))
        for embedding in ([0, 0], [1], [float("nan"), 0]):
            self.data["chunks"][0]["embedding"] = embedding
            with self.assertRaises(ValueError):
                DemoCollection(self.data)

    def test_shipped_index_matches_knowledge_base_and_bm25(self):
        from app.chunking import load_chunks
        chunks, count, _ = load_chunks(PROJECT_ROOT / "knowledge_base")
        collection = read_demo_index(DEMO_INDEX_PATH)
        self.assertEqual(count, 10)
        self.assertEqual([(c.chunk_id, c.text, c.metadata) for c in collection.chunks],
                         [(c.chunk_id, c.text, c.metadata) for c in chunks])
        self.assertEqual(collection.bm25.term_counts, BM25Index(chunks).term_counts)
        self.assertNotIn("OPENAI_API_KEY", DEMO_INDEX_PATH.read_text(encoding="utf-8"))

    def test_build_failure_preserves_previous_index(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "index.json"
            path.write_text("previous", encoding="utf-8")
            with patch("scripts.build_demo_index.DEMO_INDEX_PATH", path), \
                 patch("scripts.build_demo_index.load_settings", return_value=self.settings), \
                 patch("scripts.build_demo_index.OpenAI") as api:
                api.return_value.__enter__.return_value.embeddings.create.side_effect = RuntimeError("stub")
                with self.assertRaises(RuntimeError):
                    build_index()
            self.assertEqual(path.read_text(encoding="utf-8"), "previous")

    def test_demo_import_and_tokenizer_need_neither_chroma_nor_network(self):
        code = '''
import importlib.abc, sys
class NoChroma(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, *args):
        if fullname == "chromadb" or fullname.startswith("chromadb."):
            raise AssertionError("Chroma imported in demo")
sys.meta_path.insert(0, NoChroma())
from unittest.mock import patch
from app.main import health
from app.chunking import token_count
with patch("requests.get", side_effect=AssertionError("tokenizer downloaded")):
    assert token_count("API-429 и /v2/stock/adjust") > 0
assert health()["knowledge_base_ready"]
assert not any(m == "chromadb" or m.startswith("chromadb.") for m in sys.modules)
'''
        result = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT,
                                env={**os.environ, "SKLADNO_DEMO_MODE": "1"},
                                capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))


if __name__ == "__main__":
    unittest.main()
