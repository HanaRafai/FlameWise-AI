"""Automated checks for the V2 retrieval module."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from scripts.retrieval_v2 import V2SemanticRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_DIR = PROJECT_ROOT / "knowledge_base_v2"


class RetrievalV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.retriever = V2SemanticRetriever(V2_DIR)

    def test_index_consistency(self) -> None:
        self.assertEqual(
            self.retriever.index.ntotal,
            len(self.retriever.chunks),
        )
        self.assertEqual(
            self.retriever.metadata["chunk_count"],
            len(self.retriever.chunks),
        )
        self.assertEqual(self.retriever.metadata["index_type"], "IndexFlatIP")
        self.assertEqual(self.retriever.metadata["similarity_metric"], "cosine")

    def test_retrieval_output_structure(self) -> None:
        results = self.retriever.search(
            "How does oxygen concentration affect methanol combustion?",
            top_k=5,
        )
        self.assertEqual(len(results), 5)
        for result in results:
            self.assertIsInstance(result.similarity_score, float)
            self.assertIsInstance(result.source, str)
            self.assertIsInstance(result.page, int)
            self.assertIsInstance(result.chunk_id, str)
            self.assertIsInstance(result.validation_status, str)
            self.assertIsInstance(result.text, str)

    def test_source_metadata_matches_chunks(self) -> None:
        known_sources = {chunk["source"] for chunk in self.retriever.chunks}
        for chunk in self.retriever.chunks:
            self.assertIn(chunk["source"], known_sources)
            self.assertIn("page", chunk)
            self.assertIn("chunk_id", chunk)
            self.assertIn("validation_status", chunk)

    def test_evaluation_labels_have_basis(self) -> None:
        path = PROJECT_ROOT / "scripts" / "retrieval_evaluation.json"
        questions = json.loads(path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(questions), 6)
        for question in questions:
            self.assertTrue(question["expected_sources"])
            self.assertTrue(question["labeling_basis"])


if __name__ == "__main__":
    unittest.main()
