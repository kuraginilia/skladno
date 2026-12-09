"use strict";

// Одна и та же чистая функция используется браузером и встроенным node:test.
function formatAnswerForClipboard({ answer, status, sources = [] }) {
  if (status === "not_found" || sources.length === 0) return answer;
  const lines = sources.map(source => {
    const version = source.version?.trim();
    return `- ${source.document_title} → ${source.section_path}${version ? ` (${version})` : ""}`;
  });
  return `${answer}\n\nИсточники:\n${lines.join("\n")}`;
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { formatAnswerForClipboard };
}
