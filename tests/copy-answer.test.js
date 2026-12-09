"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const { formatAnswerForClipboard } = require("../app/static/copy-answer.js");

const source = { document_title: "API и SDK", section_path: "Лимиты запросов", version: "API v2, ред. 2.1" };

test("ответ с одним источником", () => {
  assert.equal(formatAnswerForClipboard({ status: "answered", answer: "60 запросов в минуту.", sources: [source] }),
    "60 запросов в минуту.\n\nИсточники:\n- API и SDK → Лимиты запросов (API v2, ред. 2.1)");
});

test("несколько источников сохраняют порядок", () => {
  assert.equal(formatAnswerForClipboard({ status: "answered", answer: "Корректировка запрещена.", sources: [
    source, { document_title: "Инвентаризация", section_path: "Расхождения", version: "3.0" },
  ] }), "Корректировка запрещена.\n\nИсточники:\n- API и SDK → Лимиты запросов (API v2, ред. 2.1)\n- Инвентаризация → Расхождения (3.0)");
});

test("пустой список источников не добавляет блок", () => {
  assert.equal(formatAnswerForClipboard({ status: "answered", answer: "Текст ответа.", sources: [] }), "Текст ответа.");
});

test("not_found копирует только ответ даже при наличии источников", () => {
  assert.equal(formatAnswerForClipboard({ status: "not_found", answer: "В документации нет информации.", sources: [source] }),
    "В документации нет информации.");
});

test("источник без версии, с пустой или null-версией не получает скобки", () => {
  for (const version of [undefined, "", "  ", null]) {
    assert.equal(formatAnswerForClipboard({ status: "answered", answer: "Ответ", sources: [{ ...source, version }] }),
      "Ответ\n\nИсточники:\n- API и SDK → Лимиты запросов");
  }
});

test("спецсимволы и переносы строк ответа сохраняются дословно", () => {
  const answer = '<товар> & "цена" — 1 000 ₽\n`sync_prices`\n\nPOST /v2/stock/adjust\r\nКонец 👋';
  assert.equal(formatAnswerForClipboard({ status: "answered", answer, sources: [source] }),
    answer + "\n\nИсточники:\n- API и SDK → Лимиты запросов (API v2, ред. 2.1)");
});

test("отсутствующее поле sources допустимо", () => {
  assert.equal(formatAnswerForClipboard({ status: "not_found", answer: "Напишите в поддержку." }), "Напишите в поддержку.");
});

test("форматирование не изменяет входные данные", () => {
  const data = Object.freeze({ status: "answered", answer: "Ответ", sources: Object.freeze([Object.freeze({ ...source })]) });
  const before = JSON.stringify(data);
  formatAnswerForClipboard(data);
  assert.equal(JSON.stringify(data), before);
});
