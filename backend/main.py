from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.routers import data, pdf, training, inference

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
STORAGE_DIR.mkdir(exist_ok=True)
(STORAGE_DIR / "datasets").mkdir(exist_ok=True)
(STORAGE_DIR / "models").mkdir(exist_ok=True)
(STORAGE_DIR / "uploads").mkdir(exist_ok=True)

app = FastAPI(title="Moment", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(data.router, prefix="/api/data", tags=["data"])
app.include_router(pdf.router, prefix="/api/pdf", tags=["pdf"])
app.include_router(training.router, prefix="/api/training", tags=["training"])
app.include_router(inference.router, prefix="/api/inference", tags=["inference"])


@app.get("/api/health")
def health():
    return {"status": "ok"}
