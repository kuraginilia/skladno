"use strict";

if (document.body.dataset.demoMode !== "true") {
const documentForm = document.getElementById("document-form");
const documentFile = document.getElementById("document-file");
const documentTarget = document.getElementById("document-target");
const documentUpload = document.getElementById("document-upload");
const documentRemove = document.getElementById("document-remove");
const reindexButton = document.getElementById("reindex");
const pendingDocument = document.getElementById("knowledge-pending");
const knowledgeStatus = document.getElementById("knowledge-status");
let statusTimer;
let controlsLocked = true;

function lockKnowledgeControls(locked) {
  controlsLocked = locked;
  for (const control of [documentFile, documentTarget, documentUpload, reindexButton]) {
    control.disabled = locked;
  }
  updateDocumentActions();
}

function updateDocumentActions() {
  documentRemove.disabled = controlsLocked || !documentTarget.value;
  documentUpload.textContent = documentTarget.value ? "Загрузить для замены" : "Загрузить новую инструкцию";
}

function showKnowledgeStatus(message, status) {
  knowledgeStatus.textContent = message;
  knowledgeStatus.dataset.state = status;
}

function showPendingDocument(pending) {
  if (!pending) {
    pendingDocument.textContent = "Нет изменений, ожидающих публикации.";
    return;
  }
  if (pending.operation === "remove") {
    pendingDocument.textContent = "К удалению после переиндексации: " + [pending.filename, ...pending.duplicates].join(", ");
    return;
  }
  const action = pending.operation === "replace" ? "Замена" : "Добавление";
  const lines = [action + ": " + pending.title + " · " + pending.filename + " · Версия " + pending.version,
    ...pending.warnings];
  if (pending.duplicates?.length) lines.push("Будут убраны дубликаты: " + pending.duplicates.join(", "));
  pendingDocument.textContent = lines.join("\n");
}

async function knowledgeRequest(url, options) {
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.message || "Не удалось выполнить операцию.");
    error.replacement = data.replacement;
    throw error;
  }
  return data;
}

async function refreshKnowledge() {
  clearTimeout(statusTimer);
  try {
    const state = await knowledgeRequest("/api/knowledge", { cache: "no-store" });
    const selected = documentTarget.value;
    documentTarget.replaceChildren(new Option("Добавить новую инструкцию", ""),
      ...state.documents.map(name => new Option(name, name)));
    if (state.documents.includes(selected)) documentTarget.value = selected;
    showPendingDocument(state.pending);
    showKnowledgeStatus(state.message, state.status);
    lockKnowledgeControls(state.status === "running");
    if (state.status === "running") {
      statusTimer = setTimeout(refreshKnowledge, 1000);
    } else if (state.status === "completed") {
      checkHealth();
    }
  } catch {
    showKnowledgeStatus("Не удалось проверить состояние базы. Повторяем проверку…", "failed");
    statusTimer = setTimeout(refreshKnowledge, 2500);
  }
}

function uploadKnowledgeFile(file, target) {
  const params = new URLSearchParams({ filename: file.name });
  if (target) params.set("replace", target);
  return knowledgeRequest("/api/knowledge/upload?" + params, {
    method: "POST", headers: { "Content-Type": "application/octet-stream" }, body: file,
  });
}

documentForm.addEventListener("submit", async event => {
  event.preventDefault();
  const file = documentFile.files[0];
  if (!file) return;
  lockKnowledgeControls(true);
  try {
    let uploaded;
    try {
      uploaded = await uploadKnowledgeFile(file, documentTarget.value);
    } catch (error) {
      if (!error.replacement) throw error;
      if (!window.confirm(error.message)) return;
      documentTarget.value = error.replacement;
      uploaded = await uploadKnowledgeFile(file, error.replacement);
    }
    showPendingDocument(uploaded);
    showKnowledgeStatus("Изменение подготовлено. Запустите переиндексацию.", "idle");
    documentFile.value = "";
  } catch (error) {
    showKnowledgeStatus(error.message, "failed");
  } finally {
    lockKnowledgeControls(false);
  }
});

documentTarget.addEventListener("change", updateDocumentActions);
documentRemove.addEventListener("click", async () => {
  const filename = documentTarget.value;
  if (!filename || !window.confirm("Удалить «" + filename + "» и его дубликаты при следующей переиндексации?")) return;
  lockKnowledgeControls(true);
  try {
    const params = new URLSearchParams({ filename });
    const pending = await knowledgeRequest("/api/knowledge/remove?" + params, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    showPendingDocument(pending);
    showKnowledgeStatus("Удаление подготовлено. Запустите переиндексацию.", "idle");
  } catch (error) {
    showKnowledgeStatus(error.message, "failed");
  } finally {
    lockKnowledgeControls(false);
  }
});

reindexButton.addEventListener("click", async () => {
  lockKnowledgeControls(true);
  showKnowledgeStatus("Запускаем переиндексацию…", "running");
  try {
    await knowledgeRequest("/api/knowledge/reindex", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: "{}",
    });
    await refreshKnowledge();
  } catch (error) {
    showKnowledgeStatus(error.message, "failed");
    lockKnowledgeControls(false);
  }
});

lockKnowledgeControls(true);
refreshKnowledge();
}
