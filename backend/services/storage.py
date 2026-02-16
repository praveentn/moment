import json
import shutil
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

STORAGE_DIR = Path(__file__).resolve().parent.parent.parent / "storage"
DATASETS_DIR = STORAGE_DIR / "datasets"
MODELS_DIR = STORAGE_DIR / "models"
UPLOADS_DIR = STORAGE_DIR / "uploads"


def save_dataset(name: str, df: pd.DataFrame) -> Path:
    path = DATASETS_DIR / f"{name}.csv"
    df.to_csv(path, index=False)
    return path


def load_dataset(name: str) -> pd.DataFrame:
    path = DATASETS_DIR / f"{name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Dataset '{name}' not found")
    return pd.read_csv(path)


def list_datasets() -> list[dict[str, Any]]:
    results = []
    for p in sorted(DATASETS_DIR.glob("*.csv")):
        df = pd.read_csv(p, nrows=0)
        row_count = sum(1 for _ in open(p, encoding="utf-8")) - 1  # minus header
        results.append({
            "name": p.stem,
            "filename": p.name,
            "columns": list(df.columns),
            "rows": row_count,
        })
    return results


def delete_dataset(name: str) -> bool:
    path = DATASETS_DIR / f"{name}.csv"
    if path.exists():
        path.unlink()
        return True
    return False


def save_model(name: str, model: Any, metadata: dict) -> Path:
    model_dir = MODELS_DIR / name
    model_dir.mkdir(exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    return model_dir


def load_model(name: str) -> tuple[Any, dict]:
    model_dir = MODELS_DIR / name
    if not model_dir.exists():
        raise FileNotFoundError(f"Model '{name}' not found")
    model = joblib.load(model_dir / "model.joblib")
    with open(model_dir / "metadata.json") as f:
        metadata = json.load(f)
    return model, metadata


def list_models() -> list[dict[str, Any]]:
    results = []
    for p in sorted(MODELS_DIR.iterdir()):
        if p.is_dir() and (p / "metadata.json").exists():
            with open(p / "metadata.json") as f:
                metadata = json.load(f)
            results.append({"name": p.name, **metadata})
    return results


def delete_model(name: str) -> bool:
    model_dir = MODELS_DIR / name
    if model_dir.exists():
        shutil.rmtree(model_dir)
        return True
    return False


def save_upload(filename: str, content: bytes) -> Path:
    path = UPLOADS_DIR / filename
    path.write_bytes(content)
    return path
