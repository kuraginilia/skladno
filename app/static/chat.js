"use strict";

const form = document.getElementById("question-form");
const input = document.getElementById("question");
const send = document.getElementById("send");
const sendLabel = document.getElementById("send-label");
const messages = document.getElementById("messages");
const counter = document.getElementById("counter");
const formError = document.getElementById("composer-error");
let pending = false;

// Вопросы и ответы существуют только в DOM страницы. Хранилищ и истории API нет.
function node(tag, className, text) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text !== undefined) element.textContent = text;
  return element;
}

function updateComposer() {
  counter.textContent = `${input.value.length} / 2000`;
  send.disabled = pending || !input.value.trim();
  input.disabled = pending;
  sendLabel.textContent = pending ? "Ждём ответ" : "Отправить";
  form.setAttribute("aria-busy", String(pending));
  document.querySelectorAll(".example, .retry").forEach(button => { button.disabled = pending; });
}

function renderSources(sources) {
  const section = node("section", "sources");
  section.setAttribute("aria-label", "Источники ответа");
  section.append(node("h4", "", "Источники"));
  if (!sources.length) {
    section.append(node("p", "no-sources", "Нет источников: в документах не найден ответ на этот вопрос."));
    return section;
  }
  const list = node("ul");
  for (const source of sources) {
    const item = node("li");
    const details = node("details", "source");
    details.append(node("summary", "", `${source.document_title} → ${source.section_path} → ${source.version}`));
    details.append(node("p", "source-meta", `Файл: ${source.source_file}\nФрагменты: ${source.chunk_ids.join(", ")}`));
    details.append(node("pre", "source-text", source.section_text));
    item.append(details);
    list.append(item);
  }
  section.append(list);
  return section;
}

function renderRanking(title, candidates, scoreLabel, scoreKey, isContext = false) {
  const panel = node("section", "ranking");
  const heading = node("h4", "", title);
  heading.append(node("span", "ranking-count", String(candidates.length)));
  panel.append(heading);
  if (!candidates.length) {
    panel.append(node("p", "ranking-empty", "Нет кандидатов"));
    return panel;
  }

  const list = node("ol", "ranking-list");
  for (const candidate of candidates) {
    const item = node("li", "ranking-item");
    const title = node("div", "rank-title");
    title.append(node("span", "rank-number", String(candidate.rank)),
      node("strong", "", candidate.metadata.section_path));
    item.append(title,
      node("p", "rank-document", candidate.metadata.document_title),
      node("p", "rank-score", scoreLabel + " " + candidate[scoreKey].toFixed(5)));

    if (isContext) {
      const both = candidate.vector_rank !== null && candidate.bm25_rank !== null;
      const channel = both ? "Вектор и BM25" : candidate.vector_rank !== null ? "Вектор" : "BM25";
      const flags = node("div", "candidate-tags");
      flags.append(node("span", "tag", channel),
        node("span", candidate.used_in_answer ? "tag yes" : "tag",
          candidate.used_in_answer ? "В ответе" : "Не использован"));
      item.append(flags);
    }
    const chunk = node("details", "chunk-text");
    chunk.append(node("summary", "", "Читать фрагмент"), node("pre", "", candidate.text));
    item.append(chunk);
    list.append(item);
  }
  panel.append(list);
  return panel;
}

function renderDiagnostics(data) {
  const diagnostic = data.diagnostics;
  if (!diagnostic) return null;
  const details = node("details", "diagnostics");
  const summary = node("summary", "", "Диагностика поиска");
  const used = diagnostic.context.filter(candidate => candidate.used_in_answer).length;
  summary.append(node("span", "diagnostic-count",
    "В контексте: " + diagnostic.context.length + " · В ответе: " + used));
  const body = node("div", "diagnostics-body");
  const rewrite = node("div", "rewrite");
  rewrite.append(node("strong", "", "Переформулированный запрос"),
    node("p", "", diagnostic.rewritten_query || "Поиск по исходному вопросу"));
  const grid = node("div", "rankings");
  grid.append(
    renderRanking("Векторный поиск", diagnostic.vector_candidates, "Similarity", "similarity"),
    renderRanking("BM25", diagnostic.bm25_candidates, "Score", "bm25_score"),
    renderRanking("Контекст после RRF", diagnostic.context, "RRF", "rrf_score", true),
  );
  body.append(rewrite, grid);
  details.append(summary, body);
  return details;
}

function renderCopyAction(data) {
  const actions = node("div", "answer-actions");
  const button = node("button", "copy-answer", "Копировать");
  button.type = "button";
  button.setAttribute("aria-live", "polite");
  const error = node("span", "copy-error");
  error.setAttribute("role", "status");
  let resetTimer;
  button.addEventListener("click", async () => {
    clearTimeout(resetTimer);
    error.textContent = "";
    button.disabled = true;
    button.textContent = "Копировать";
    try {
      await navigator.clipboard.writeText(formatAnswerForClipboard(data));
      button.textContent = "Скопировано";
      resetTimer = setTimeout(() => { button.textContent = "Копировать"; }, 2000);
    } catch {
      error.textContent = "Не удалось скопировать. Разрешите доступ к буферу обмена или выделите текст вручную.";
    } finally {
      button.disabled = false;
    }
  });
  actions.append(button, error);
  return actions;
}

function renderAnswer(data) {
  const response = node("div", `response ${data.status === "not_found" ? "not-found" : "answered"}`);
  const header = node("div", "response-header");
  header.append(node("span", "assistant-label", "Складно"));
  header.append(node("span", "status-badge", data.status === "not_found" ? "Нет информации в документах" : "Ответ по документам"));
  response.append(header, node("p", "answer-text", data.answer), renderCopyAction(data), renderSources(data.sources));
  const diagnostics = renderDiagnostics(data);
  if (diagnostics) response.append(diagnostics);
  return response;
}

function renderError(text, question) {
  const response = node("div", "response error");
  const header = node("div", "response-header");
  header.append(node("span", "assistant-label", "Складно"), node("span", "status-badge", "Запрос не выполнен"));
  const retry = node("button", "retry", "Вернуть вопрос в поле ввода");
  retry.type = "button";
  retry.addEventListener("click", () => {
    input.value = question;
    updateComposer();
    input.focus();
  });
  response.append(header, node("p", "answer-text", text), retry);
  return response;
}

async function submitQuestion(event) {
  event.preventDefault();
  if (pending) return;
  const question = input.value.trim();
  if (!question || question.length > 2000) {
    formError.textContent = "Введите вопрос длиной от 1 до 2000 символов.";
    formError.hidden = false;
    input.focus();
    return;
  }
  formError.hidden = true;
  document.getElementById("empty-state")?.remove();
  const turn = node("section", "turn");
  turn.setAttribute("aria-label", "Вопрос и ответ");
  const user = node("div", "question");
  user.append(node("span", "message-label", "Вы"), node("p", "", question));
  const loading = node("div", "pending");
  loading.setAttribute("role", "status");
  loading.append(node("span", "spinner"), node("span", "", "Ищем в документах и готовим ответ…"));
  turn.append(user, loading);
  messages.append(turn);
  input.value = "";
  pending = true;
  updateComposer();
  turn.scrollIntoView({ block: "nearest", behavior: "smooth" });
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 55000);
  try {
    // Получаем диагностику сразу: её раскрытие после ответа не требует запроса.
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, diagnostics: true }),
      signal: controller.signal,
    });
    let data;
    try { data = await response.json(); } catch { throw new Error("Сервер вернул непонятный ответ. Повторите вопрос."); }
    if (!response.ok) throw new Error(typeof data.message === "string" ? data.message : "Не удалось получить ответ. Повторите вопрос.");
    if (!["answered", "not_found"].includes(data.status) || typeof data.answer !== "string" || !Array.isArray(data.sources)) {
      throw new Error("Не удалось прочитать ответ сервера. Повторите вопрос.");
    }
    loading.replaceWith(renderAnswer(data));
  } catch (error) {
    const message = error.name === "AbortError"
      ? "Сервер не ответил вовремя. Повторите вопрос."
      : error instanceof TypeError ? "Не удалось связаться с сервером. Проверьте подключение и повторите вопрос." : error.message;
    loading.replaceWith(renderError(message, question));
  } finally {
    clearTimeout(timer);
    pending = false;
    updateComposer();
    input.focus({ preventScroll: true });
  }
}

form.addEventListener("submit", submitQuestion);
input.addEventListener("input", () => { formError.hidden = true; updateComposer(); });
input.addEventListener("keydown", event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!pending) form.requestSubmit();
  }
});
document.querySelectorAll(".example").forEach(button => button.addEventListener("click", () => {
  input.value = button.dataset.question;
  updateComposer();
  input.focus();
}));

async function checkHealth() {
  const indicator = document.getElementById("health");
  try {
    const response = await fetch("/api/health", { cache: "no-store" });
    if (!response.ok) throw new Error();
    const data = await response.json();
    indicator.textContent = data.knowledge_base_ready ? "База знаний готова" : "База знаний пуста";
    indicator.classList.toggle("ready", data.knowledge_base_ready);
    indicator.classList.toggle("unready", !data.knowledge_base_ready);
  } catch {
    indicator.textContent = "Сервер недоступен";
    indicator.classList.add("unready");
  }
}

updateComposer();
checkHealth();
