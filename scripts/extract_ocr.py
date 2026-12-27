
from pathlib import Path
import subprocess
import pymupdf

PDF_PATH = Path("source_documents/20120016855.pdf")
OUTPUT_PATH = Path("source_documents/20120016855_ocr.txt")
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


def extract_page(page):
    image = page.get_pixmap(dpi=300, alpha=False)

    result = subprocess.run(
        [TESSERACT_PATH, "stdin", "stdout", "-l", "eng"],
        input=image.tobytes("png"),
        capture_output=True,
        check=True,
    )

    return result.stdout.decode("utf-8", errors="replace")


def main():
    extracted_pages = []

    with pymupdf.open(PDF_PATH) as doc:
        for page_number, page in enumerate(doc, start=1):
            print(f"Processing page {page_number}/{len(doc)}...")

            text = extract_page(page)

            extracted_pages.append(
                f"\n{'=' * 60}\n"
                f"PAGE {page_number}\n"
                f"{'=' * 60}\n"
                f"{text}"
            )

    OUTPUT_PATH.write_text(
        "\n".join(extracted_pages),
        encoding="utf-8",
    )

    print(f"\nOCR completed: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
