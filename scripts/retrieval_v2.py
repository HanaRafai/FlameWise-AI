"""Reusable semantic retrieval for the FlameWise V2 knowledge base.

The V2 index contains L2-normalized embeddings in a FAISS IndexFlatIP index.
For normalized vectors, inner product is cosine similarity, so FAISS scores
can be returned directly without an L2-to-cosine conversion.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_BASE_DIR = Path(__file__).resolve().parent.parent / "knowledge_base_v2"


@dataclass(frozen=True)
class RetrievedPassage:
    """A retrieved passage with citation and validation metadata."""

    similarity_score: float
    source: str
    page: int
    chunk_id: str
    validation_status: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "similarity_score": self.similarity_score,
            "source": self.source,
            "page": self.page,
            "chunk_id": self.chunk_id,
            "validation_status": self.validation_status,
            "text": self.text,
        }


class V2SemanticRetriever:
    """Load and query the existing V2 FAISS index."""

    def __init__(self, base_dir: str | Path = DEFAULT_BASE_DIR) -> None:
        self.base_dir = Path(base_dir)
        self.chunks = self._load_json("chunks.json")
        self.metadata = self._load_json("metadata.json")
        self.index = faiss.read_index(str(self.base_dir / "faiss_index.bin"))

        self._validate_index()
        self.model: SentenceTransformer | None = None

    def _load_json(self, filename: str) -> Any:
        path = self.base_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"V2 retrieval file not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _validate_index(self) -> None:
        expected_count = self.metadata.get("chunk_count")
        if expected_count != len(self.chunks):
            raise ValueError(
                "V2 metadata/chunks mismatch: "
                f"metadata={expected_count}, chunks={len(self.chunks)}"
            )
        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                "V2 FAISS/chunks mismatch: "
                f"index={self.index.ntotal}, chunks={len(self.chunks)}"
            )
        if self.metadata.get("index_type") != "IndexFlatIP":
            raise ValueError("V2 index is not the expected IndexFlatIP index.")
        if self.metadata.get("similarity_metric") != "cosine":
            raise ValueError("V2 metadata does not declare cosine similarity.")

    def _get_model(self) -> SentenceTransformer:
        if self.model is None:
            self.model = SentenceTransformer(self.metadata["embedding_model"])
        return self.model

    def search(self, query: str, top_k: int = 5) -> list[RetrievedPassage]:
        """Return up to ``top_k`` passages ordered by cosine similarity."""
        if not query or not query.strip():
            raise ValueError("query must contain at least one non-whitespace character")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_vector = self._get_model().encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        query_vector = np.ascontiguousarray(query_vector, dtype=np.float32)

        scores, indices = self.index.search(query_vector, top_k)
        results: list[RetrievedPassage] = []

        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            chunk = self.chunks[int(index)]
            results.append(
                RetrievedPassage(
                    similarity_score=round(float(score), 6),
                    source=chunk["source"],
                    page=int(chunk["page"]),
                    chunk_id=chunk["chunk_id"],
                    validation_status=chunk.get(
                        "validation_status",
                        "extraction_not_manually_verified",
                    ),
                    text=chunk["text"],
                )
            )

        return results

