
import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path("knowledge_base_v2")

chunks = json.loads(
    (BASE_DIR / "chunks.json").read_text(encoding="utf-8")
)

metadata = json.loads(
    (BASE_DIR / "metadata.json").read_text(encoding="utf-8")
)

index = faiss.read_index(str(BASE_DIR / "faiss_index.bin"))

model = SentenceTransformer(metadata["embedding_model"])

if index.ntotal != len(chunks):
    raise RuntimeError("FAISS index and chunk count do not match.")


def search(query, top_k=5):
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    query_vector = np.ascontiguousarray(
        query_vector,
        dtype=np.float32,
    )

    scores, indices = index.search(query_vector, top_k)

    print(f"\nQUESTION: {query}")
    print("=" * 70)

    for rank, (score, idx) in enumerate(
        zip(scores[0], indices[0]), start=1
    ):
        if idx < 0:
            continue

        chunk = chunks[int(idx)]

        print(f"\nResult {rank}")
        print(f"Similarity: {score:.4f}")
        print(f"Source: {chunk['source']}")
        print(f"PDF page: {chunk['page']}")
        print(f"Validation: {chunk['validation_status']}")
        print(f"Text: {chunk['text'][:450]}...")


def main():
    questions = [
        "What causes flame extinction in microgravity?",
        "How does oxygen concentration affect methanol droplet combustion?",
        "What is cool-flame extinction during heptane droplet burning?",
    ]

    for question in questions:
        search(question)


if __name__ == "__main__":
    main()
