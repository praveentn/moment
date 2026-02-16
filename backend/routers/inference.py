import uuid

from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
import numpy as np

from backend.services.storage import load_model, save_upload, list_models
from backend.services.embeddings import encode_sentences
from backend.services.pdf_extractor import extract_sentences_from_pdf

router = APIRouter()


class SentenceInferenceRequest(BaseModel):
    model_name: str
    sentences: list[str]


@router.post("/sentences")
def predict_sentences(req: SentenceInferenceRequest):
    try:
        model, metadata = load_model(req.model_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model '{req.model_name}' not found")

    embeddings = encode_sentences(req.sentences)
    predictions = np.atleast_1d(model.predict(embeddings))

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(embeddings)

    results = []
    for i, sentence in enumerate(req.sentences):
        result = {
            "sentence": sentence,
            "prediction": "relevant" if predictions[i] == 1 else "irrelevant",
        }
        if probabilities is not None:
            result["confidence"] = float(probabilities[i][1])
        results.append(result)

    return {"results": results, "model": req.model_name}


@router.post("/pdf")
async def predict_pdf(
    model_name: str = Form(...),
    file: UploadFile = File(...),
):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    try:
        model, metadata = load_model(model_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not found")

    content = await file.read()
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    pdf_path = save_upload(filename, content)

    try:
        sentences_data = extract_sentences_from_pdf(str(pdf_path))
    finally:
        pdf_path.unlink(missing_ok=True)

    if not sentences_data:
        raise HTTPException(status_code=400, detail="No text found in PDF")

    sentences = [s["sentence"] for s in sentences_data]
    embeddings = encode_sentences(sentences)
    predictions = model.predict(embeddings)

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(embeddings)

    # Build sentence-level results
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

    # Page-level aggregation using weighted average of confidence scores
    page_results = {}
    for r in sentence_results:
        page = r["page"]
        if page not in page_results:
            page_results[page] = {"scores": [], "total": 0}
        conf = r.get("confidence", 1.0 if r["prediction"] == "relevant" else 0.0)
        page_results[page]["scores"].append(conf)
        page_results[page]["total"] += 1

    page_summary = []
    for page in sorted(page_results.keys()):
        scores = page_results[page]["scores"]
        avg_score = float(np.mean(scores))
        page_summary.append({
            "page": page,
            "relevance_score": round(avg_score, 4),
            "prediction": "relevant" if avg_score >= 0.5 else "irrelevant",
            "total_sentences": page_results[page]["total"],
            "relevant_sentences": sum(1 for s in scores if s >= 0.5),
        })

    return {
        "filename": file.filename,
        "model": model_name,
        "sentence_results": sentence_results,
        "page_results": page_summary,
    }
