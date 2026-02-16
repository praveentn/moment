import asyncio
import json
import time
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
import numpy as np
from sklearn.model_selection import train_test_split

from backend.services.storage import (
    load_dataset, save_model, list_models, delete_model,
)
from backend.services.embeddings import encode_sentences
from backend.services.classifiers import (
    CLASSIFIER_REGISTRY, create_classifier, compute_metrics,
    NNWrapper,
)

router = APIRouter()


class TrainRequest(BaseModel):
    dataset_name: str
    classifier_type: str
    model_name: str
    params: dict[str, Any] = {}
    test_size: float = 0.2
    val_size: float = 0.1


@router.get("/classifiers")
def get_classifiers():
    return CLASSIFIER_REGISTRY


@router.get("/models")
def get_models():
    return list_models()


@router.delete("/models/{name}")
def remove_model(name: str):
    if delete_model(name):
        return {"message": f"Model '{name}' deleted"}
    raise HTTPException(status_code=404, detail=f"Model '{name}' not found")


@router.post("/train")
async def train_model(req: TrainRequest):
    if req.classifier_type not in CLASSIFIER_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Unknown classifier: {req.classifier_type}")

    try:
        df = load_dataset(req.dataset_name)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"Dataset '{req.dataset_name}' not found")

    sentences = df["sentence"].tolist()
    labels = df["relevance"].map({"relevant": 1, "irrelevant": 0})
    if labels.isna().any():
        labels = df["relevance"].astype(int)
    y = labels.values

    async def event_stream():
        try:
            yield {"event": "progress", "data": json.dumps({
                "stage": "embedding", "message": "Generating embeddings...", "progress": 0
            })}
            await asyncio.sleep(0.05)

            X = encode_sentences(sentences)

            yield {"event": "progress", "data": json.dumps({
                "stage": "embedding", "message": "Embeddings generated", "progress": 100
            })}
            await asyncio.sleep(0.05)

            # Split data
            X_temp, X_test, y_temp, y_test = train_test_split(
                X, y, test_size=req.test_size, random_state=42, stratify=y
            )
            val_ratio = req.val_size / (1 - req.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp
            )

            yield {"event": "progress", "data": json.dumps({
                "stage": "splitting",
                "message": f"Data split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}",
                "progress": 100,
            })}
            await asyncio.sleep(0.05)

            # Create and train
            model = create_classifier(
                req.classifier_type, req.params, input_size=X.shape[1]
            )

            loss_history = []

            if isinstance(model, NNWrapper):
                def nn_progress(epoch, total, loss):
                    loss_history.append({"epoch": epoch, "loss": round(loss, 6)})

                yield {"event": "progress", "data": json.dumps({
                    "stage": "training", "message": "Training neural network...", "progress": 0
                })}
                await asyncio.sleep(0.05)

                model.fit(X_train, y_train, progress_callback=nn_progress)
                loss_history = [{"epoch": h["epoch"], "loss": h["loss"]} for h in loss_history]

                # Send loss history in batches
                for i in range(0, len(loss_history), 5):
                    batch = loss_history[i:i+5]
                    pct = int((batch[-1]["epoch"] / model.epochs) * 100)
                    yield {"event": "loss", "data": json.dumps({
                        "history": batch, "progress": pct
                    })}
                    await asyncio.sleep(0.01)
            else:
                yield {"event": "progress", "data": json.dumps({
                    "stage": "training", "message": f"Training {req.classifier_type}...", "progress": 0
                })}
                await asyncio.sleep(0.05)

                model.fit(X_train, y_train)

                yield {"event": "progress", "data": json.dumps({
                    "stage": "training", "message": "Training complete", "progress": 100
                })}
                await asyncio.sleep(0.05)

            # Evaluate
            train_pred = model.predict(X_train)
            val_pred = model.predict(X_val)
            test_pred = model.predict(X_test)

            train_metrics = compute_metrics(y_train, train_pred)
            val_metrics = compute_metrics(y_val, val_pred)
            test_metrics = compute_metrics(y_test, test_pred)

            yield {"event": "metrics", "data": json.dumps({
                "train": train_metrics,
                "val": val_metrics,
                "test": test_metrics,
            })}
            await asyncio.sleep(0.05)

            # Save model
            metadata = {
                "classifier_type": req.classifier_type,
                "classifier_name": CLASSIFIER_REGISTRY[req.classifier_type]["name"],
                "dataset": req.dataset_name,
                "params": req.params,
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "loss_history": loss_history,
                "train_size": len(X_train),
                "val_size": len(X_val),
                "test_size": len(X_test),
            }
            save_model(req.model_name, model, metadata)

            yield {"event": "complete", "data": json.dumps({
                "message": f"Model '{req.model_name}' saved successfully",
                "model_name": req.model_name,
            })}

        except Exception as e:
            yield {"event": "error", "data": json.dumps({"message": str(e)})}

    return EventSourceResponse(event_stream())
