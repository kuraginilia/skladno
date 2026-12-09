from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from app.chunking import load_chunks, parse_document, split_section, token_count
from app.config import PROJECT_ROOT


class ChunkingTests(unittest.TestCase):
    def parse(self, text):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sample.md"
            path.write_text(text, encoding="utf-8")
            return parse_document(path)

    def test_real_documents_and_exceptions(self):
        chunks, documents, warnings = load_chunks(PROJECT_ROOT / "knowledge_base")
        self.assertEqual(documents, 10)
        self.assertEqual(len(chunks), 44)
        self.assertEqual(warnings, [])
        self.assertEqual(len({c.chunk_id for c in chunks}), 44)
        for chunk in chunks:
            self.assertLessEqual(token_count(chunk.text), 700)
            self.assertTrue(chunk.metadata["document_title"])
            self.assertTrue(chunk.metadata["section_path"])
            self.assertTrue(chunk.metadata["version"])
            self.assertIn(chunk.metadata["section_text"], chunk.text)
            self.assertNotIn("version:", chunk.text)
        api = next(c for c in chunks if c.metadata["source_file"] == "07_api.md")
        self.assertEqual(api.metadata["version"], "API v2, ред. 2.1")
        discrepancy = next(c for c in chunks if "Расхождения" in c.metadata["section_path"])
        self.assertIn("10%", discrepancy.text)
        self.assertIn("Администратор", discrepancy.text)
        repeated, _, _ = load_chunks(PROJECT_ROOT / "knowledge_base")
        self.assertEqual([c.chunk_id for c in chunks], [c.chunk_id for c in repeated])

    def test_intro_nested_headings_empty_sections_and_code(self):
        chunks, warnings = self.parse("---\ntitle: Название\nsource: sample.md\nversion: '1'\n---\n# Название\nВведение.\n## Первый\nПравило.\n### Детали\nУсловие.\n## Пустой\n## Код\n```md\n## Не заголовок\n```\n")
        self.assertEqual([c.metadata["section_path"] for c in chunks], ["Первый", "Первый → Детали", "Код"])
        self.assertIn("Введение.", chunks[0].text)
        self.assertIn("## Не заголовок", chunks[-1].text)
        self.assertEqual(chunks[0].metadata["document_title"], "Название")
        self.assertEqual(warnings, [])

    def test_metadata_priority_and_source_mismatch(self):
        chunks, warnings = self.parse("---\ntitle: Из YAML\nsource: other.md\nversion: '1'\ncategory: Правила\nupdated: 2026-10-01\n---\n# Из H1\n## Раздел\nТекст.")
        self.assertEqual(chunks[0].metadata["document_title"], "Из YAML")
        self.assertEqual(chunks[0].metadata["source_file"], "sample.md")
        self.assertEqual(len(warnings), 1)
        changed, _ = self.parse("---\ntitle: Из YAML\nsource: sample.md\nversion: '1'\n---\n# Из H1\n## Раздел\nИзменённый текст.")
        self.assertNotEqual(chunks[0].chunk_id, changed[0].chunk_id)

    def test_missing_version_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "version"):
            self.parse("---\ntitle: Документ\nsource: sample.md\n---\n## Правило\nСодержимое.")

    def test_broken_yaml_stops_parsing(self):
        for text in ("---\ntitle: Без конца", "---\ntitle: [\n---\n## Раздел\nТекст"):
            with self.assertRaises(ValueError):
                self.parse(text)

    def test_long_section_preserves_blocks_and_rejects_oversized_list(self):
        block = "Самостоятельный абзац. " * 50
        body = "\n\n".join([block] * 5)
        parts = split_section("Документ", "Раздел", body)
        self.assertGreater(len(parts), 1)
        self.assertTrue(all(token_count(part) <= 700 for part in parts))
        self.assertEqual(sum(part.count(block.strip()) for part in parts), 5)
        with self.assertRaises(ValueError):
            split_section("Документ", "Раздел", "- Правило и исключение.\n" * 300)


if __name__ == "__main__":
    unittest.main()
