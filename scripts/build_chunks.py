
import json
import re
from pathlib import Path
from collections import Counter

INPUT_PATH = Path("knowledge_base_v2/extracted_pages.json")
OUTPUT_PATH = Path("knowledge_base_v2/chunks.json")

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
MIN_PAGE_WORDS = 30
MIN_TRAILING_WORDS = 80


def normalize_text(text):
    """Normalize whitespace without changing scientific values."""
    text = text.replace("\u00ad", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", " ", text)
    return text.strip()


def split_sentences(text):
    """Split on likely sentence boundaries."""
    return re.split(r"(?<=[.!?])\s+(?=[A-Z])", text)


def split_long_sentence(sentence):
    """Split unusually long sentences into manageable pieces."""
    words = sentence.split()

    if len(words) <= CHUNK_SIZE:
        return [sentence]

    return [
        " ".join(words[i:i + CHUNK_SIZE])
        for i in range(0, len(words), CHUNK_SIZE)
    ]


def chunk_page(page):
    text = normalize_text(page["text"])

    if len(text.split()) < MIN_PAGE_WORDS:
        return []

    sentences = []

    for sentence in split_sentences(text):
        sentences.extend(split_long_sentence(sentence))

    chunks_text = []
    current = []
    current_words = 0

    for sentence in sentences:
        sentence_words = len(sentence.split())

        if current and current_words + sentence_words > CHUNK_SIZE:
            chunks_text.append(" ".join(current))

            # Carry forward the last sentence only when it fits.
            last_sentence = current[-1]
            last_words = len(last_sentence.split())

            if last_words <= CHUNK_OVERLAP:
                current = [last_sentence]
                current_words = last_words
            else:
                current = []
                current_words = 0

        current.append(sentence)
        current_words += sentence_words

    if current:
        final_text = " ".join(current)

        if (
            chunks_text
            and len(final_text.split()) < MIN_TRAILING_WORDS
        ):
            # Avoid repeating an overlap sentence in the merged chunk.
            previous = chunks_text[-1]
            overlap = current[0] if current else ""

            if overlap and previous.endswith(overlap):
                final_text = " ".join(current[1:])

            if final_text.strip():
                chunks_text[-1] += " " + final_text
        else:
            chunks_text.append(final_text)

    chunks = []

    for index, chunk_text in enumerate(chunks_text, start=1):
        chunks.append({
            "chunk_id": (
                f"{Path(page['source']).stem}"
                f"_p{page['page']}_c{index}"
            ),
            "source": page["source"],
            "page": page["page"],
            "text": chunk_text,
            "word_count": len(chunk_text.split()),
            "extraction_method": page["extraction_method"],
            "validation_status": page.get(
                "validation_status",
                "extraction_not_manually_verified"
            ),
        })

    return chunks


def main():
    if not INPUT_PATH.exists():
        print("ERROR: Extracted pages file not found.")
        return

    pages = json.loads(
        INPUT_PATH.read_text(encoding="utf-8")
    )

    all_chunks = []

    for page in pages:
        # Table IX is a multi-page experimental data table.
        # Its PDF text extraction does not preserve row alignment.
        if (
            page["source"] == "20150023456.pdf"
            and 26 <= page["page"] <= 34
        ):
            continue

        all_chunks.extend(chunk_page(page))


    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_PATH.write_text(
        json.dumps(
            all_chunks,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("Total pages:", len(pages))
    print("Total chunks:", len(all_chunks))
    print("Output:", OUTPUT_PATH)

    print("\nChunks by document:")

    counts = Counter(
        chunk["source"] for chunk in all_chunks
    )

    for source, count in sorted(counts.items()):
        print(f"  {source}: {count}")

    if all_chunks:
        sizes = [
            chunk["word_count"]
            for chunk in all_chunks
        ]

        print("\nMinimum chunk size:", min(sizes))
        print("Maximum chunk size:", max(sizes))
        print(
            "Average chunk size:",
            round(sum(sizes) / len(sizes), 1)
        )

        print("\nQuality statistics:")
        print(
            "Under 50 words:",
            sum(size < 50 for size in sizes)
        )
        print(
            "Under 100 words:",
            sum(size < 100 for size in sizes)
        )
        print(
            "100-199 words:",
            sum(100 <= size < 200 for size in sizes)
        )
        print(
            "200+ words:",
            sum(size >= 200 for size in sizes)
        )

        texts = [
            chunk["text"].strip().lower()
            for chunk in all_chunks
        ]

        duplicates = sum(
            count - 1
            for count in Counter(texts).values()
        )

        print("Duplicate chunks:", duplicates)


if __name__ == "__main__":
        
    main()

