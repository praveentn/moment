import numpy as np
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def encode_sentences(sentences: list[str], batch_size: int = 64) -> np.ndarray:
    model = get_model()
    embeddings = model.encode(sentences, batch_size=batch_size, show_progress_bar=False)
    return np.array(embeddings)
