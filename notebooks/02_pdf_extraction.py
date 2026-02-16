"""
02 - PDF Extraction & Labeling
===============================
Extract sentences from a PDF using PyMuPDF + NLTK, then save as a labeled CSV.

Usage:
    python 02_pdf_extraction.py --pdf path/to/document.pdf --name my_dataset --relevance relevant
    python 02_pdf_extraction.py --pdf path/to/document.pdf --name my_dataset --relevance irrelevant
    # or run cells in a Jupyter notebook
"""

import argparse
import csv
from pathlib import Path

import fitz  # PyMuPDF
import nltk
from nltk.tokenize import sent_tokenize

nltk.download("punkt_tab", quiet=True)

# ── Configuration ──────────────────────────────────────────────────────────────
STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage" / "datasets"


def extract_sentences_from_pdf(pdf_path: str) -> list[dict]:
    """Extract sentences from each page of a PDF.

    Returns: [{"page": int, "sentence": str}, ...]
    """
    doc = fitz.open(pdf_path)
    results = []
    for page_num in range(len(doc)):
        page = doc[page_num]
        text = page.get_text("text").strip()
        if not text:
            continue
        sentences = sent_tokenize(text)
        for sentence in sentences:
            cleaned = sentence.strip()
            if cleaned:
                results.append({"page": page_num + 1, "sentence": cleaned})
    doc.close()
    return results


def save_labeled_data(
    sentences: list[dict],
    name: str,
    default_relevance: str = "relevant",
    output_dir: Path = STORAGE_DIR,
) -> Path:
    """Save extracted sentences as a labeled CSV dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{name}.csv"

    rows = [
        {"page": s["page"], "sentence": s["sentence"], "relevance": default_relevance}
        for s in sentences
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["page", "sentence", "relevance"])
        writer.writeheader()
        writer.writerows(rows)

    return output_path


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract sentences from PDF and save as labeled CSV")
    parser.add_argument("--pdf", required=True, help="Path to the PDF file")
    parser.add_argument("--name", required=True, help="Name for the output dataset")
    parser.add_argument(
        "--relevance", default="relevant", choices=["relevant", "irrelevant"],
        help="Default label for all sentences (default: relevant)",
    )
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"Error: PDF file not found: {pdf_path}")
        exit(1)

    print(f"Extracting sentences from: {pdf_path}")
    sentences = extract_sentences_from_pdf(str(pdf_path))
    print(f"  Found {len(sentences)} sentences across {len(set(s['page'] for s in sentences))} pages")

    output = save_labeled_data(sentences, args.name, args.relevance)
    print(f"  Saved to: {output}")
    print(f"  Label: {args.relevance}")

    # Preview
    print(f"\nPreview (first 5 rows):")
    for s in sentences[:5]:
        print(f"  Page {s['page']}: {s['sentence'][:80]}...")
