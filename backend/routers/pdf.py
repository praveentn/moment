import uuid
from fastapi import APIRouter, UploadFile, File, HTTPException

from backend.services.pdf_extractor import extract_sentences_from_pdf
from backend.services.storage import save_upload, UPLOADS_DIR

router = APIRouter()


@router.post("/extract")
async def extract_pdf(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    content = await file.read()
    filename = f"{uuid.uuid4().hex}_{file.filename}"
    pdf_path = save_upload(filename, content)

    try:
        sentences = extract_sentences_from_pdf(str(pdf_path))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"PDF extraction failed: {e}")
    finally:
        pdf_path.unlink(missing_ok=True)

    if not sentences:
        raise HTTPException(status_code=400, detail="No text found in PDF")

    pages = sorted(set(s["page"] for s in sentences))
    return {
        "filename": file.filename,
        "total_pages": len(pages),
        "total_sentences": len(sentences),
        "sentences": sentences,
    }
