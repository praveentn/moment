from fastapi import APIRouter, HTTPException, UploadFile, File
from pydantic import BaseModel
import pandas as pd
import io

from backend.services.storage import (
    save_dataset, load_dataset, list_datasets, delete_dataset,
)

router = APIRouter()


class LabeledData(BaseModel):
    name: str
    rows: list[dict]


@router.get("/datasets")
def get_datasets():
    return list_datasets()


@router.get("/datasets/{name}")
def get_dataset(name: str):
    try:
        df = load_dataset(name)
        return {
            "name": name,
            "columns": list(df.columns),
            "rows": df.to_dict(orient="records"),
            "total": len(df),
        }
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")


@router.post("/datasets")
def create_dataset(data: LabeledData):
    df = pd.DataFrame(data.rows)
    required_cols = {"page", "sentence", "relevance"}
    if not required_cols.issubset(set(df.columns)):
        raise HTTPException(
            status_code=400,
            detail=f"Dataset must contain columns: {required_cols}",
        )
    save_dataset(data.name, df)
    return {"message": f"Dataset '{data.name}' saved", "rows": len(df)}


@router.post("/datasets/upload")
def upload_dataset(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    content = file.file.read()
    df = pd.read_csv(io.BytesIO(content))
    required_cols = {"page", "sentence", "relevance"}
    if not required_cols.issubset(set(df.columns)):
        raise HTTPException(
            status_code=400,
            detail=f"CSV must contain columns: {required_cols}",
        )
    name = file.filename.rsplit(".", 1)[0]
    save_dataset(name, df)
    return {"message": f"Dataset '{name}' saved", "rows": len(df)}


@router.delete("/datasets/{name}")
def remove_dataset(name: str):
    if delete_dataset(name):
        return {"message": f"Dataset '{name}' deleted"}
    raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found")
