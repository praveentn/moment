"""
03 - Train Model
================
Load a labeled dataset, generate embeddings, train a classifier, and save the model.

Usage:
    python 03_train_model.py --dataset dummy_dataset --classifier logistic_regression --model-name my_model
    python 03_train_model.py --dataset dummy_dataset --classifier neural_network --model-name nn_model --epochs 50
    # or run cells in a Jupyter notebook

Available classifiers:
    logistic_regression, svm, random_forest, gradient_boosting, xgboost, neural_network
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sentence_transformers import SentenceTransformer

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "storage" / "datasets"
MODELS_DIR = PROJECT_ROOT / "storage" / "models"

# ── Embeddings ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def encode_sentences(sentences: list[str], batch_size: int = 64) -> np.ndarray:
    print(f"Loading sentence-transformers model: {EMBEDDING_MODEL_NAME}")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print(f"Encoding {len(sentences)} sentences...")
    embeddings = model.encode(sentences, batch_size=batch_size, show_progress_bar=True)
    return np.array(embeddings)


# ── Neural Network ─────────────────────────────────────────────────────────────
class SimpleNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)


class NNWrapper:
    """Sklearn-compatible wrapper around PyTorch neural network."""

    def __init__(self, input_size: int, hidden_size: int = 128,
                 epochs: int = 50, learning_rate: float = 0.001,
                 batch_size: int = 32):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.epochs = epochs
        self.lr = learning_rate
        self.batch_size = batch_size
        self.model = SimpleNN(input_size, hidden_size)
        self.loss_history: list[float] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "NNWrapper":
        device = torch.device("cpu")
        self.model.to(device)

        X_t = torch.FloatTensor(X).to(device)
        y_t = torch.FloatTensor(y).to(device).unsqueeze(1)

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.BCELoss()

        self.loss_history = []
        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                output = self.model(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * batch_X.size(0)

            avg_loss = epoch_loss / len(dataset)
            self.loss_history.append(avg_loss)

            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"  Epoch {epoch+1}/{self.epochs} - Loss: {avg_loss:.6f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            probs = self.model(torch.FloatTensor(X)).squeeze().numpy()
            return (np.atleast_1d(probs) >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            probs = self.model(torch.FloatTensor(X)).squeeze().numpy()
            probs = np.atleast_1d(probs)
            return np.column_stack([1 - probs, probs])


# ── Classifier factory ─────────────────────────────────────────────────────────
def create_classifier(classifier_type: str, params: dict, input_size: int = 0):
    if classifier_type == "logistic_regression":
        return LogisticRegression(C=params.get("C", 1.0), max_iter=params.get("max_iter", 1000))
    elif classifier_type == "svm":
        return SVC(C=params.get("C", 1.0), kernel=params.get("kernel", "rbf"), probability=True)
    elif classifier_type == "random_forest":
        return RandomForestClassifier(n_estimators=params.get("n_estimators", 100), max_depth=params.get("max_depth", 10))
    elif classifier_type == "gradient_boosting":
        return GradientBoostingClassifier(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 0.1), max_depth=params.get("max_depth", 3))
    elif classifier_type == "xgboost":
        return xgb.XGBClassifier(n_estimators=params.get("n_estimators", 100), learning_rate=params.get("learning_rate", 0.1), max_depth=params.get("max_depth", 6), use_label_encoder=False, eval_metric="logloss")
    elif classifier_type == "neural_network":
        return NNWrapper(input_size=input_size, hidden_size=params.get("hidden_size", 128), epochs=params.get("epochs", 50), learning_rate=params.get("learning_rate", 0.001), batch_size=params.get("batch_size", 32))
    else:
        raise ValueError(f"Unknown classifier: {classifier_type}")


# ── Metrics ────────────────────────────────────────────────────────────────────
def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }


def print_metrics(label: str, metrics: dict):
    print(f"\n  {label}:")
    print(f"    Accuracy:  {metrics['accuracy']:.4f}")
    print(f"    Precision: {metrics['precision']:.4f}")
    print(f"    Recall:    {metrics['recall']:.4f}")
    print(f"    F1 Score:  {metrics['f1']:.4f}")
    cm = metrics["confusion_matrix"]
    print(f"    Confusion Matrix:")
    print(f"      Pred Irr  Pred Rel")
    print(f"      {cm[0][0]:>7}  {cm[0][1]:>8}   (Actual Irrelevant)")
    print(f"      {cm[1][0]:>7}  {cm[1][1]:>8}   (Actual Relevant)")


# ── Main ───────────────────────────────────────────────────────────────────────
def train(
    dataset_name: str,
    classifier_type: str,
    model_name: str,
    params: dict | None = None,
    test_size: float = 0.2,
    val_size: float = 0.1,
):
    params = params or {}

    # Load dataset
    csv_path = DATASETS_DIR / f"{dataset_name}.csv"
    if not csv_path.exists():
        print(f"Error: Dataset not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(csv_path)
    print(f"Loaded dataset: {dataset_name} ({len(df)} rows)")
    print(f"  Relevant:   {(df['relevance'] == 'relevant').sum()}")
    print(f"  Irrelevant: {(df['relevance'] == 'irrelevant').sum()}")

    sentences = df["sentence"].tolist()
    labels = df["relevance"].map({"relevant": 1, "irrelevant": 0})
    if labels.isna().any():
        labels = df["relevance"].astype(int)
    y = labels.values

    # Embeddings
    X = encode_sentences(sentences)
    print(f"Embeddings shape: {X.shape}")

    # Split
    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y)
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=val_ratio, random_state=42, stratify=y_temp)
    print(f"\nData split: train={len(X_train)}, val={len(X_val)}, test={len(X_test)}")

    # Train
    print(f"\nTraining {classifier_type}...")
    model = create_classifier(classifier_type, params, input_size=X.shape[1])
    model.fit(X_train, y_train)

    # Evaluate
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    train_metrics = compute_metrics(y_train, train_pred)
    val_metrics = compute_metrics(y_val, val_pred)
    test_metrics = compute_metrics(y_test, test_pred)

    print_metrics("Train", train_metrics)
    print_metrics("Validation", val_metrics)
    print_metrics("Test", test_metrics)

    # Save
    model_dir = MODELS_DIR / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib")

    metadata = {
        "classifier_type": classifier_type,
        "dataset": dataset_name,
        "params": params,
        "train_metrics": train_metrics,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "loss_history": getattr(model, "loss_history", []),
        "train_size": len(X_train),
        "val_size": len(X_val),
        "test_size": len(X_test),
    }
    with open(model_dir / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nModel saved to: {model_dir}")
    return model, metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a sentence classifier")
    parser.add_argument("--dataset", required=True, help="Dataset name (without .csv)")
    parser.add_argument("--classifier", required=True,
                        choices=["logistic_regression", "svm", "random_forest",
                                 "gradient_boosting", "xgboost", "neural_network"])
    parser.add_argument("--model-name", required=True, help="Name to save the model as")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    # Hyperparameters (optional overrides)
    parser.add_argument("--C", type=float, default=None)
    parser.add_argument("--kernel", type=str, default=None)
    parser.add_argument("--n-estimators", type=int, default=None)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--hidden-size", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    # Build params dict from provided args
    params = {}
    param_map = {
        "C": args.C, "kernel": args.kernel, "n_estimators": args.n_estimators,
        "max_depth": args.max_depth, "learning_rate": args.learning_rate,
        "hidden_size": args.hidden_size, "epochs": args.epochs, "batch_size": args.batch_size,
    }
    for k, v in param_map.items():
        if v is not None:
            params[k] = v

    train(args.dataset, args.classifier, args.model_name, params, args.test_size, args.val_size)
