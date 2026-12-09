from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chromadb
from chromadb.config import Settings as ChromaSettings
from openai import OpenAIError

from app.bm25 import BM25Hit, BM25Index
from app.chunking import Chunk, token_count
from app.config import COLLECTION_NAME, Settings, load_settings
from app.search import Candidate, open_collection, search, select_context, source_in_context


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(chroma_path=Path("unused"))

    def candidate(self, name, similarity, text="Правило школы."):
        return Candidate(name, text, {}, 1 - similarity)

    def test_vector_only_keeps_candidates_regardless_of_similarity(self):
        result = select_context([self.candidate("low", 0.1), self.candidate("best", 0.8)], self.settings)
        self.assertEqual(result.context_ids, ["best", "low"])
        self.assertAlmostEqual(result.candidates[0].similarity, 0.8)
        self.assertEqual(result.bm25_candidates, [])

    def test_rrf_combines_ranks_and_deduplicates_before_selection(self):
        vector = [self.candidate("b", 0.9), self.candidate("common", 0.1)]
        bm25 = [BM25Hit(Chunk("a", "Только BM25", {}), 100),
                BM25Hit(Chunk("common", "Общий чанк", {}), 1)]
        result = select_context(vector, self.settings, bm25)
        self.assertEqual(result.context_ids, ["common", "a", "b"])
        self.assertAlmostEqual(result.context[0].rrf_score, 2 / 62)
        self.assertEqual(result.context[0].vector_rank, 2)
        self.assertEqual(result.context[0].bm25_rank, 2)
        self.assertEqual(result.context[1].bm25_score, 100)
        self.assertEqual(result.context_text.count("[common]"), 1)

    def test_search_uses_both_channels_on_the_same_published_collection(self):
        settings = replace(self.settings, openai_api_key="fixture", embedding_dimensions=2)
        with patch("app.search.open_collection") as open_index, patch("app.search.OpenAI") as api:
            inventory = {"document_title": "Инвентаризация", "section_path": "Подсчёт"}
            imports = {"document_title": "Импорт товаров", "section_path": "Ошибки импорта", "section_text": "private body"}
            collection = open_index.return_value
            collection.count.return_value = 3
            collection.query.return_value = {
                "ids": [["vector"]], "documents": [["Остатки"]], "metadatas": [[inventory]],
                "distances": [[0.8]],
            }
            collection.get.return_value = {
                "ids": ["vector", "code", "part2"], "documents": ["Остатки", "Код IMP-204", "Дополнение"],
                "metadatas": [inventory, imports, imports],
            }
            client = api.return_value.__enter__.return_value
            rewrite = client.responses.create
            rewrite.return_value = SimpleNamespace(status="completed", output_text="Ошибка импорта IMP-204; «Складно»")
            embeddings = client.embeddings.create
            embeddings.return_value = SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1.0, 0.0])])
            with patch("app.search.BM25Index.search", autospec=True, side_effect=BM25Index.search) as lexical:
                result = search("IMP-204", settings)
                self.assertEqual(lexical.call_args.args[1], "IMP-204\nОшибка импорта IMP-204")
            self.assertEqual(result.rewritten_query, "Ошибка импорта IMP-204")
            self.assertEqual(rewrite.call_args.kwargs["model"], settings.query_rewrite_model)
            self.assertFalse(rewrite.call_args.kwargs["store"])
            self.assertEqual(json.loads(rewrite.call_args.kwargs["input"]), {
                "question": "IMP-204",
                "outline": {"Импорт товаров": ["Ошибки импорта"], "Инвентаризация": ["Подсчёт"]},
            })
            self.assertEqual(embeddings.call_args.kwargs["input"], ["IMP-204\nОшибка импорта IMP-204"])
            self.assertEqual([c.chunk_id for c in result.vector_candidates], ["vector"])
            self.assertEqual([c.chunk_id for c in result.bm25_candidates], ["code"])
            self.assertEqual(result.context_ids, ["code", "vector"])
            collection.query.assert_called_once()
            collection.get.assert_called_once()
            embeddings.assert_called_once()
            with patch("app.search.BM25Index.search", side_effect=RuntimeError("BM25 failed")):
                with self.assertRaisesRegex(RuntimeError, "BM25 failed"):
                    search("IMP-204", settings)
            collection.get.return_value["metadatas"][0] = dict(inventory, section_path="Результаты")
            rewrite.side_effect = OpenAIError("mock failure")
            result = search("IMP-204", settings)
            outline = json.loads(rewrite.call_args.kwargs["input"])["outline"]
            self.assertEqual(outline["Инвентаризация"], ["Результаты"])
            self.assertIsNone(result.rewritten_query)
            self.assertEqual(embeddings.call_args.kwargs["input"], ["IMP-204"])
            self.assertEqual([c.chunk_id for c in result.bm25_candidates], ["code"])

    def test_expectations_use_document_and_section(self):
        context = [Candidate("api", "API", {
            "document_title": "API и SDK", "section_path": "Основные методы",
        }), Candidate("inv", "Инвентаризация", {
            "document_title": "Инвентаризация", "section_path": "Расхождения и проведение",
        })]
        self.assertEqual(source_in_context(
            "API и SDK → Основные методы; Инвентаризация → Расхождения", context), "Да")
        self.assertEqual(source_in_context("Тарифы → Смена тарифа (+ Тарифы)", context), "Нет: Смена тарифа")
        self.assertTrue(source_in_context("—", context).startswith("Н/П"))

    def test_whole_chunk_budget_skips_oversized_and_keeps_smaller(self):
        candidates = [self.candidate("big", 0.9, "Очень длинный текст. " * 30),
                      self.candidate("small", 0.8)]
        result = select_context(candidates, replace(self.settings, context_max_tokens=30))
        self.assertEqual(result.context_ids, ["small"])
        self.assertEqual(result.candidates[0].exclusion_reason, "token_budget")
        self.assertEqual(result.context_tokens, token_count(result.context_text))
        self.assertLessEqual(result.context_tokens, 30)

    def test_chunk_limit_and_duplicate(self):
        items = [self.candidate("same", 0.9), self.candidate("same", 0.8)]
        items += [self.candidate(str(i), 0.7) for i in range(7)]
        result = select_context(items, self.settings)
        self.assertEqual(len(result.context_ids), 6)
        self.assertEqual(len(set(result.context_ids)), 6)
        self.assertEqual(sum(c.chunk_id == "same" for c in result.candidates), 1)
        self.assertEqual(result.candidates[-1].exclusion_reason, "chunk_limit")

    def test_empty_context(self):
        result = select_context([], self.settings)
        self.assertEqual(result.context_ids, [])
        self.assertEqual(result.context_tokens, 0)
        self.assertEqual(result.context_text, "")

    def test_invalid_question_never_calls_api(self):
        with patch("app.search.OpenAI") as api:
            for question in ("   ", "x" * 2001):
                with self.assertRaises(ValueError):
                    search(question, self.settings)
            api.assert_not_called()

    def test_missing_and_empty_index_never_call_api(self):
        with TemporaryDirectory() as folder, patch("app.search.OpenAI") as api:
            settings = replace(self.settings, chroma_path=Path(folder))
            with self.assertRaisesRegex(ValueError, "Запустите индексацию"):
                search("Вопрос", settings)
            db = chromadb.PersistentClient(path=folder, settings=ChromaSettings(anonymized_telemetry=False))
            try:
                with self.assertRaisesRegex(ValueError, "Запустите индексацию"):
                    search("Вопрос", settings)
                collection = db.create_collection(COLLECTION_NAME, embedding_function=None)
                with self.assertRaisesRegex(ValueError, "Запустите индексацию"):
                    search("Вопрос", settings)
                collection.add(ids=["one"], embeddings=[[1.0, 0.0]])
                with self.assertRaisesRegex(ValueError, "не совпадают"):
                    open_collection(settings)
                api.assert_not_called()
            finally:
                db._system.stop()

    def test_config_rejects_over_budget(self):
        for values in ({"RETRIEVAL_CANDIDATES": "9"},
                       {"CONTEXT_MAX_CHUNKS": "7"}, {"CONTEXT_MAX_TOKENS": "3001"}):
            with patch("app.config.dotenv_values", return_value=values):
                with self.assertRaises(ValueError):
                    load_settings()


if __name__ == "__main__":
    unittest.main()
