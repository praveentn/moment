"""
04 - Inference
==============
Load a trained model and classify sentences or a PDF document.

Usage:
    # Classify sentences
    python 04_inference.py --model my_model --sentences "This is a test sentence" "Another sentence"

    # Classify a PDF
    python 04_inference.py --model my_model --pdf path/to/document.pdf

    # or run cells in a Jupyter notebook
"""

import argparse
import json
from pathlib import Path

import numpy as np
import joblib
import fitz  # PyMuPDF
import nltk
from nltk.tokenize import sent_tokenize
from sentence_transformers import SentenceTransformer

nltk.download("punkt_tab", quiet=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "storage" / "models"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


# ── Helpers ────────────────────────────────────────────────────────────────────
def load_model(model_name: str):
    model_dir = MODELS_DIR / model_name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model '{model_name}' not found at {model_dir}")
    model = joblib.load(model_dir / "model.joblib")
    with open(model_dir / "metadata.json") as f:
        metadata = json.load(f)
    return model, metadata


def encode_sentences(sentences: list[str]) -> np.ndarray:
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return np.array(model.encode(sentences, show_progress_bar=False))


def extract_sentences_from_pdf(pdf_path: str) -> list[dict]:
    doc = fitz.open(pdf_path)
    results = []
    for page_num in range(len(doc)):
        text = doc[page_num].get_text("text").strip()
        if not text:
            continue
        for sentence in sent_tokenize(text):
            cleaned = sentence.strip()
            if cleaned:
                results.append({"page": page_num + 1, "sentence": cleaned})
    doc.close()
    return results


# ── Predict sentences ──────────────────────────────────────────────────────────
def predict_sentences(model, sentences: list[str]) -> list[dict]:
    embeddings = encode_sentences(sentences)
    predictions = np.atleast_1d(model.predict(embeddings))

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(embeddings)

    results = []
    for i, sentence in enumerate(sentences):
        result = {
            "sentence": sentence,
            "prediction": "relevant" if predictions[i] == 1 else "irrelevant",
        }
        if probabilities is not None:
            result["confidence"] = float(probabilities[i][1])
        results.append(result)
    return results


# ── Predict PDF ────────────────────────────────────────────────────────────────
def predict_pdf(model, pdf_path: str) -> tuple[list[dict], list[dict]]:
    sentences_data = extract_sentences_from_pdf(pdf_path)
    if not sentences_data:
        raise ValueError("No text found in PDF")

    sentences = [s["sentence"] for s in sentences_data]
    embeddings = encode_sentences(sentences)
    predictions = np.atleast_1d(model.predict(embeddings))

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(embeddings)

    # Sentence-level results
    sentence_results = []
    for i, s_data in enumerate(sentences_data):
        result = {
            "page": s_data["page"],
            "sentence": s_data["sentence"],
            "prediction": "relevant" if predictions[i] == 1 else "irrelevant",
        }
        if probabilities is not None:
            result["confidence"] = float(probabilities[i][1])
        sentence_results.append(result)

    # Page-level aggregation
    page_data = {}
    for r in sentence_results:
        page = r["page"]
        if page not in page_data:
            page_data[page] = {"scores": [], "total": 0}
        conf = r.get("confidence", 1.0 if r["prediction"] == "relevant" else 0.0)
        page_data[page]["scores"].append(conf)
        page_data[page]["total"] += 1

    page_results = []
    for page in sorted(page_data.keys()):
        scores = page_data[page]["scores"]
        avg = float(np.mean(scores))
        page_results.append({
            "page": page,
            "relevance_score": round(avg, 4),
            "prediction": "relevant" if avg >= 0.5 else "irrelevant",
            "total_sentences": page_data[page]["total"],
            "relevant_sentences": sum(1 for s in scores if s >= 0.5),
        })

    return sentence_results, page_results


# ── Display ────────────────────────────────────────────────────────────────────
def print_sentence_results(results: list[dict]):
    print(f"\n{'Sentence':<70} {'Prediction':<12} {'Confidence':>10}")
    print("-" * 95)
    for r in results:
        sent = r["sentence"][:67] + "..." if len(r["sentence"]) > 70 else r["sentence"]
        conf = f"{r['confidence']:.1%}" if "confidence" in r else "-"
        print(f"{sent:<70} {r['prediction']:<12} {conf:>10}")


def print_page_results(results: list[dict]):
    print(f"\n{'Page':<6} {'Prediction':<12} {'Score':>8} {'Relevant':>10} {'Total':>7}")
    print("-" * 50)
    for r in results:
        print(f"{r['page']:<6} {r['prediction']:<12} {r['relevance_score']:>7.1%} "
              f"{r['relevant_sentences']:>10} {r['total_sentences']:>7}")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run inference with a trained model")
    parser.add_argument("--model", required=True, help="Name of the saved model")
    parser.add_argument("--sentences", nargs="+", help="One or more sentences to classify")
    parser.add_argument("--pdf", help="Path to a PDF file to classify")
    args = parser.parse_args()

    if not args.sentences and not args.pdf:
        parser.error("Provide either --sentences or --pdf")

    print(f"Loading model: {args.model}")
    model, metadata = load_model(args.model)
    print(f"  Classifier: {metadata['classifier_type']}")
    print(f"  Trained on: {metadata['dataset']}")

    if args.sentences:
        results = predict_sentences(model, args.sentences)
        print_sentence_results(results)

    if args.pdf:
        pdf_path = Path(args.pdf)
        if not pdf_path.exists():
            print(f"Error: PDF not found: {pdf_path}")
            exit(1)

        print(f"\nClassifying PDF: {pdf_path.name}")
        sentence_results, page_results = predict_pdf(model, str(pdf_path))

        print(f"\n=== Page-Level Results ===")
        print_page_results(page_results)

        print(f"\n=== Sentence-Level Results ({len(sentence_results)} sentences) ===")
        print_sentence_results(sentence_results)
