import unittest

from app.bm25 import BM25Index, tokenize
from app.chunking import Chunk


class BM25Tests(unittest.TestCase):
    def test_technical_tokens_and_punctuation(self):
        examples = {
            "**IMP-204**, (SYNC-404).": ["imp-204", "sync-404"],
            "client.sync_prices(items)": ["client", "sync_prices", "items"],
            "POST /v2/stock/adjust.": ["post", "/v2/stock/adjust"],
            "Как изменить остатки на складе?": ["как", "изменить", "остатки", "на", "складе"],
        }
        for text, expected in examples.items():
            with self.subTest(text=text):
                self.assertEqual(tokenize(text), expected)

    def test_exact_identifiers_find_only_matching_chunks(self):
        index = BM25Index([
            Chunk("import", "**IMP-204** — дубликат SKU.", {}),
            Chunk("sdk", "Вызов client.sync_prices(items).", {}),
            Chunk("api", "POST /v2/stock/adjust — корректировка.", {}),
            Chunk("parts", "imp 204 sync prices v2 stock adjust.", {}),
        ])
        for question, expected_id in [
            ("imp-204", "import"),
            ("SYNC_PRICES", "sdk"),
            ("/V2/STOCK/ADJUST", "api"),
        ]:
            with self.subTest(question=question):
                hits = index.search(question)
                self.assertEqual([hit.chunk.chunk_id for hit in hits], [expected_id])
                self.assertGreater(hits[0].score, 0)

    def test_empty_results_without_matches(self):
        index = BM25Index([Chunk("id", "IMP-204", {})])
        for question in ("IMP-404", "204", "???"):
            self.assertEqual(index.search(question), [])
        self.assertEqual(BM25Index([]).search("IMP-204"), [])

    def test_rank_limit_and_tie_break(self):
        index = BM25Index([
            Chunk("b", "остаток", {}),
            Chunk("a", "остаток", {}),
            Chunk("c", "остаток товара на складе", {}),
        ])
        hits = index.search("остаток", limit=2)
        self.assertEqual([hit.chunk.chunk_id for hit in hits], ["a", "b"])
        self.assertEqual(hits[0].score, hits[1].score)
