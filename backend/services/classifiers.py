import time
from typing import Any, Generator

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)
from sklearn.model_selection import train_test_split
import xgboost as xgb
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

CLASSIFIER_REGISTRY = {
    "logistic_regression": {
        "name": "Logistic Regression",
        "params": {
            "C": {"type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
            "max_iter": {"type": "int", "default": 1000, "min": 100, "max": 10000},
        },
    },
    "svm": {
        "name": "Support Vector Machine",
        "params": {
            "C": {"type": "float", "default": 1.0, "min": 0.001, "max": 100.0},
            "kernel": {"type": "select", "default": "rbf", "options": ["linear", "rbf", "poly"]},
        },
    },
    "random_forest": {
        "name": "Random Forest",
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 1000},
            "max_depth": {"type": "int", "default": 10, "min": 1, "max": 100},
        },
    },
    "gradient_boosting": {
        "name": "Gradient Boosting",
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 1000},
            "learning_rate": {"type": "float", "default": 0.1, "min": 0.001, "max": 1.0},
            "max_depth": {"type": "int", "default": 3, "min": 1, "max": 20},
        },
    },
    "xgboost": {
        "name": "XGBoost",
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 1000},
            "learning_rate": {"type": "float", "default": 0.1, "min": 0.001, "max": 1.0},
            "max_depth": {"type": "int", "default": 6, "min": 1, "max": 20},
        },
    },
    "neural_network": {
        "name": "Neural Network",
        "params": {
            "hidden_size": {"type": "int", "default": 128, "min": 16, "max": 512},
            "epochs": {"type": "int", "default": 50, "min": 5, "max": 500},
            "learning_rate": {"type": "float", "default": 0.001, "min": 0.0001, "max": 0.1},
            "batch_size": {"type": "int", "default": 32, "min": 8, "max": 256},
        },
    },
}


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
    """Sklearn-compatible wrapper around the PyTorch neural network."""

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

    def fit(self, X: np.ndarray, y: np.ndarray,
            progress_callback=None) -> "NNWrapper":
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

            if progress_callback:
                progress_callback(epoch + 1, self.epochs, avg_loss)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            probs = self.model(X_t).squeeze().numpy()
            return (probs >= 0.5).astype(int)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            probs = self.model(X_t).squeeze().numpy()
            if probs.ndim == 0:
                probs = np.array([probs])
            return np.column_stack([1 - probs, probs])


def create_classifier(classifier_type: str, params: dict[str, Any],
                      input_size: int = 0) -> Any:
    if classifier_type == "logistic_regression":
        return LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 1000),
        )
    elif classifier_type == "svm":
        return SVC(
            C=params.get("C", 1.0),
            kernel=params.get("kernel", "rbf"),
            probability=True,
        )
    elif classifier_type == "random_forest":
        return RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", 10),
        )
    elif classifier_type == "gradient_boosting":
        return GradientBoostingClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 3),
        )
    elif classifier_type == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=params.get("n_estimators", 100),
            learning_rate=params.get("learning_rate", 0.1),
            max_depth=params.get("max_depth", 6),
            use_label_encoder=False,
            eval_metric="logloss",
        )
    elif classifier_type == "neural_network":
        return NNWrapper(
            input_size=input_size,
            hidden_size=params.get("hidden_size", 128),
            epochs=params.get("epochs", 50),
            learning_rate=params.get("learning_rate", 0.001),
            batch_size=params.get("batch_size", 32),
        )
    else:
        raise ValueError(f"Unknown classifier: {classifier_type}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
    }


def train_sklearn_model(model: Any, X_train: np.ndarray, y_train: np.ndarray,
                        X_val: np.ndarray, y_val: np.ndarray,
                        progress_callback=None) -> dict:
    """Train a sklearn-style model and return metrics."""
    if progress_callback:
        progress_callback("fitting", 0, 1)

    model.fit(X_train, y_train)

    if progress_callback:
        progress_callback("evaluating", 1, 1)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)

    return {
        "train_metrics": compute_metrics(y_train, train_pred),
        "val_metrics": compute_metrics(y_val, val_pred),
    }
