import fitz  # PyMuPDF
import nltk
from nltk.tokenize import sent_tokenize

nltk.download("punkt_tab", quiet=True)


def extract_sentences_from_pdf(pdf_path: str) -> list[dict]:
    """Extract sentences from each page of a PDF.

    Returns a list of dicts: [{"page": int, "sentence": str}, ...]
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
                results.append({
                    "page": page_num + 1,
                    "sentence": cleaned,
                })
    doc.close()
    return results
