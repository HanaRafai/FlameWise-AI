
import json
import re
from pathlib import Path

import pymupdf

SOURCE_DIR = Path("source_documents")
OUTPUT_PATH = Path("knowledge_base_v2/extracted_pages.json")

OCR_FILENAME = "20120016855.pdf"
OCR_TEXT_PATH = SOURCE_DIR / "20120016855_ocr.txt"


def clean_text(text):
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_pages(pdf_path):
    pages = []

    with pymupdf.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            pages.append({
                "source": pdf_path.name,
                "page": page_number,
                "text": clean_text(page.get_text("text")),
                "extraction_method": "PyMuPDF",
            })

    return pages


def extract_ocr_pages():
    text = OCR_TEXT_PATH.read_text(encoding="utf-8")

    sections = re.split(
        r"={60}\nPAGE (\d+)\n={60}\n",
        text,
    )

    pages = []

    for i in range(1, len(sections), 2):
        page_number = int(sections[i])
        page_text = sections[i + 1]

        pages.append({
            "source": OCR_FILENAME,
            "page": page_number,
            "text": clean_text(page_text),
            "extraction_method": "Tesseract OCR",
            "validation_status": "partially_validated",
        })

    return pages


def main():
    all_pages = []

    for pdf_path in sorted(SOURCE_DIR.glob("*.pdf")):
        print(f"Processing: {pdf_path.name}")

        if pdf_path.name == OCR_FILENAME:
            pages = extract_ocr_pages()
        else:
            pages = extract_pdf_pages(pdf_path)

        all_pages.extend(pages)
        print(f"  Extracted {len(pages)} pages")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(all_pages, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nTotal pages extracted: {len(all_pages)}")
    print(f"Saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()