
import json
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

BASE_DIR = Path("knowledge_base_v2")
CHUNKS_PATH = BASE_DIR / "chunks.json"
INDEX_PATH = BASE_DIR / "faiss_index.bin"
METADATA_PATH = BASE_DIR / "metadata.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def main():
    print("Loading chunks...", flush=True)

    chunks = json.loads(
        CHUNKS_PATH.read_text(encoding="utf-8")
    )

    if not chunks:
        raise ValueError("No chunks found.")

    texts = [chunk["text"] for chunk in chunks]

    print(f"Loaded {len(texts)} chunks.", flush=True)

    print("Loading embedding model...", flush=True)

    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings...", flush=True)

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.ascontiguousarray(
        embeddings,
        dtype=np.float32,
    )

    dimension = embeddings.shape[1]

    print(f"Embedding dimension: {dimension}", flush=True)

    # Normalized embeddings + inner product = cosine similarity.
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    if index.ntotal != len(chunks):
        raise RuntimeError("FAISS index size mismatch.")

    faiss.write_index(index, str(INDEX_PATH))

    metadata = {
        "embedding_model": MODEL_NAME,
        "embedding_dimension": dimension,
        "similarity_metric": "cosine",
        "index_type": "IndexFlatIP",
        "chunk_count": len(chunks),
        "source_count": len(set(c["source"] for c in chunks)),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "chunks_file": CHUNKS_PATH.name,
        "index_file": INDEX_PATH.name,
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("\nFAISS index created successfully!")
    print("Indexed chunks:", index.ntotal)
    print("Embedding dimension:", dimension)
    print("Index saved to:", INDEX_PATH)
    print("Metadata saved to:", METADATA_PATH)


if __name__ == "__main__":
    main()
