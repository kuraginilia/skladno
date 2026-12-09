from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace
import json
import unittest
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient
from openai import APIConnectionError, AuthenticationError

from app.answers import (InvalidModelAnswer, ModelAnswer, NOT_FOUND_MESSAGE,
                         answer_question, validate_answer)
from app.bm25 import BM25Hit
from app.chunking import Chunk, token_count
from app.config import Settings
from app.main import app
from app.search import Candidate, SearchError, select_context


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(chroma_path=Path("unused"))
        metadata = {"document_title": "Правила школы", "section_path": "Тарифы", "source_file": "rules.md",
                    "version": "3.2"}
        self.selected = Candidate("selected", "Правила школы\nТарифы\nЦена — 4 900 ₽.", metadata, 0.1)
        self.excluded = Candidate("excluded", "Не должно попасть в промпт", metadata, 0.9)
        self.result = select_context(
            [self.selected, self.excluded], replace(self.settings, context_max_chunks=1),
            [BM25Hit(Chunk("selected", self.selected.text, metadata), 3.2)],
        )
        self.result.rewritten_query = "Тарифы и стоимость"
        self.client = TestClient(app)

    def draft(self, status="answered", answer="Цена — 4 900 ₽.", ids=None):
        return ModelAnswer(status=status, answer=answer, used_chunk_ids=["selected"] if ids is None else ids)

    def call_with_draft(self, draft, diagnostics=True, question="Сколько стоит?"):
        with patch("app.answers.search", return_value=self.result), patch("app.answers.OpenAI") as api:
            parse = api.return_value.__enter__.return_value.responses.parse
            parse.return_value = SimpleNamespace(status="completed", output_parsed=draft)
            payload = answer_question(question, diagnostics, self.settings)
            return payload, parse.call_args.kwargs

    def test_only_selected_context_no_history_and_no_storage(self):
        payload, kwargs = self.call_with_draft(self.draft())
        self.assertEqual(payload["status"], "answered")
        self.assertTrue(payload["llm_called"])
        self.assertEqual(payload["sources"][0]["document_title"], "Правила школы")
        self.assertEqual(payload["sources"][0]["chunk_ids"], ["selected"])
        self.assertEqual(payload["sources"][0]["version"], "3.2")
        self.assertFalse(kwargs["store"])
        self.assertNotIn("previous_response_id", kwargs)
        self.assertNotIn("conversation", kwargs)
        self.assertNotIn("tools", kwargs)
        data = json.loads(kwargs["input"])
        self.assertEqual(set(data), {"question", "context"})
        self.assertEqual(data["question"], "Сколько стоит?")
        self.assertEqual(data["context"], self.result.context_text)
        self.assertNotIn("Не должно попасть", data["context"])
        self.assertLessEqual(token_count(data["context"]), 3000)
        self.assertTrue(payload["diagnostics"]["candidates"][0]["used_in_answer"])
        self.assertFalse(payload["diagnostics"]["candidates"][1]["used_in_answer"])
        diagnostic = payload["diagnostics"]
        self.assertEqual(diagnostic["rewritten_query"], "Тарифы и стоимость")
        self.assertEqual([row["chunk_id"] for row in diagnostic["vector_candidates"]], ["selected", "excluded"])
        self.assertEqual([row["chunk_id"] for row in diagnostic["bm25_candidates"]], ["selected"])
        self.assertEqual([row["chunk_id"] for row in diagnostic["context"]], ["selected"])
        self.assertAlmostEqual(diagnostic["context"][0]["rrf_score"], 2 / 61)
        self.assertEqual(diagnostic["vector_candidates"][1]["exclusion_reason"], "chunk_limit")

    def test_semantic_not_found_with_nonempty_context(self):
        payload, _ = self.call_with_draft(self.draft("not_found", "Этот текст не должен показываться", []))
        self.assertEqual(payload["status"], "not_found")
        self.assertEqual(payload["answer"], f"{NOT_FOUND_MESSAGE}.")
        self.assertEqual(payload["sources"], [])
        self.assertTrue(payload["llm_called"])
        self.assertEqual(payload["diagnostics"]["not_found_reason"], "answer_not_in_context")
        self.assertTrue(payload["diagnostics"]["context_ids"])
        self.assertFalse(any(c["used_in_answer"] for c in payload["diagnostics"]["candidates"]))

    def test_empty_context_never_calls_llm(self):
        empty = select_context([], self.settings)
        with patch("app.answers.search", return_value=empty), patch("app.answers.OpenAI") as api:
            payload = answer_question("Неизвестная услуга?", True, self.settings)
            api.assert_not_called()
        self.assertEqual(payload["status"], "not_found")
        self.assertFalse(payload["llm_called"])
        self.assertEqual(payload["sources"], [])
        self.assertEqual(payload["diagnostics"]["not_found_reason"], "no_context")

    def test_integration_not_found_uses_support_email_from_index(self):
        candidate = Candidate("store", "Подключение интернет-магазина через вебхук.", self.selected.metadata, 0.1)
        self.result = select_context([candidate], self.settings)
        self.result.support_text = "Служба поддержки: help@example.test"
        with patch("app.answers.search", return_value=self.result), patch("app.answers.OpenAI") as api:
            parse = api.return_value.__enter__.return_value.responses.parse
            parse.return_value = SimpleNamespace(status="completed", output_parsed=self.draft(
                "not_found", "Интеграция есть через вебхук", [],
            ))
            payload = answer_question("Есть ли интеграция с 1С?", True, self.settings)
        self.assertEqual(payload["status"], "not_found")
        self.assertEqual(payload["sources"], [])
        self.assertIn("help@example.test", payload["answer"])
        self.assertNotIn("вебхук", payload["answer"])

    def test_partial_error_answer_cites_only_used_chunk(self):
        code = Candidate("code", "STK-422: недостаточный остаток.", dict(
            self.selected.metadata, section_path="Склады и остатки",
        ), 0.2)
        unrelated = Candidate("user", "Отключение пользователя.", dict(
            self.selected.metadata, section_path="Отключение пользователя",
        ), 0.1)
        self.result = select_context([unrelated, code], self.settings)
        payload, request = self.call_with_draft(self.draft(
            answer="STK-422 означает недостаточный остаток. О сроках исправления сведений нет.", ids=["code"],
        ), question="Что означает STK-422 и сколько займёт исправление?")
        self.assertIn("STK-422", json.loads(request["input"])["question"])
        self.assertEqual(payload["status"], "answered")
        self.assertIn("сведений нет", payload["answer"])
        self.assertEqual([(source["section_path"], source["version"]) for source in payload["sources"]],
                         [("Склады и остатки", "3.2")])

    def test_unknown_or_excluded_source_is_rejected(self):
        for chunk_id in ("unknown", "excluded"):
            with self.assertRaises(InvalidModelAnswer):
                self.call_with_draft(self.draft(ids=[chunk_id]))
        # Даже флага in_context недостаточно: ID должен быть в фактически отправленном наборе.
        self.result.context_ids = []
        with self.assertRaises(InvalidModelAnswer):
            validate_answer(self.draft(), self.result)

    def test_answered_requires_text_and_sources_not_found_has_no_sources(self):
        for draft in (self.draft(answer="  "), self.draft(ids=[]), self.draft("not_found")):
            with self.assertRaises(InvalidModelAnswer):
                validate_answer(draft, self.result)

    def test_deduplicates_document_section_and_chunk_ids(self):
        second = Candidate("part2", "Дополнительное правило.", self.selected.metadata, 0.2)
        result = select_context([self.selected, second], self.settings)
        sources = validate_answer(self.draft(ids=["selected", "selected", "part2"]), result)
        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["chunk_ids"], ["selected", "part2"])

    def test_refusal_or_incomplete_response_is_error(self):
        for status, parsed in (("completed", None), ("incomplete", self.draft())):
            with patch("app.answers.search", return_value=self.result), patch("app.answers.OpenAI") as api:
                api.return_value.__enter__.return_value.responses.parse.return_value = SimpleNamespace(
                    status=status, output_parsed=parsed)
                with self.assertRaises(InvalidModelAnswer):
                    answer_question("Вопрос", settings=self.settings)

    def test_diagnostics_absent_unless_requested(self):
        payload, _ = self.call_with_draft(self.draft(), diagnostics=False)
        self.assertNotIn("diagnostics", payload)

    def test_expired_deadline_does_not_call_llm(self):
        with patch("app.answers.search", return_value=self.result), patch("app.answers.OpenAI") as api:
            with self.assertRaises(TimeoutError):
                answer_question("Вопрос", settings=self.settings, timeout=0)
            api.assert_not_called()

    def test_api_validates_input_in_russian_before_work(self):
        bad_requests = [{"question": " "}, {"question": "x" * 2001}, {"question": 123},
                        {"question": "Вопрос", "history": []}, {"question": "Вопрос", "diagnostics": "yes"}]
        with patch("app.main.answer_question") as worker:
            for body in bad_requests:
                response = self.client.post("/api/ask", json=body)
                self.assertEqual(response.status_code, 422)
                self.assertIn("Некорректный запрос", response.json()["message"])
            worker.assert_not_called()

    def test_api_success_contract_and_trimmed_question(self):
        expected = {"status": "not_found", "answer": NOT_FOUND_MESSAGE, "sources": [], "llm_called": True}
        with patch("app.main.answer_question", return_value=expected) as worker:
            response = self.client.post("/api/ask", json={"question": "  Вопрос  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), expected)
        worker.assert_called_once_with("Вопрос", False)

    def test_api_missing_index_and_bad_model_answer_are_500(self):
        for error in (SearchError("База знаний пуста. Запустите индексацию"),
                      InvalidModelAnswer("Не удалось подтвердить источники ответа. Повторите вопрос")):
            with patch("app.main.answer_question", side_effect=error):
                response = self.client.post("/api/ask", json={"question": "Вопрос"})
                self.assertEqual(response.status_code, 500)
                self.assertEqual(response.json()["message"], str(error))

    def test_api_auth_timeout_and_unexpected_errors_are_safe_500(self):
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        error = AuthenticationError("Do not expose provider details", response=httpx.Response(401, request=request), body=None)
        for error in (error, APIConnectionError(request=request), TimeoutError(), RuntimeError("Do not expose provider details")):
            with patch("app.main.answer_question", side_effect=error):
                response = self.client.post("/api/ask", json={"question": "Вопрос"})
                self.assertEqual(response.status_code, 500)
                self.assertIn("message", response.json())
                self.assertNotIn("Do not expose", response.text)


if __name__ == "__main__":
    unittest.main()
