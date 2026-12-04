"""Load any of the five trained models and run predictions with one interface."""

from pathlib import Path

import joblib
import numpy as np
import torch

from src.model import GRURegressor, LSTMRegressor, SimpleRNNRegressor

BASE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = BASE_DIR / "models"
SCALER_FILE = "scaler_fd001.joblib"

MODEL_NAMES = ["LSTM", "GRU", "SimpleRNN", "RandomForest", "LinearRegression"]

TORCH_MODELS = {
    "LSTM": (LSTMRegressor, "lstm_rul_fd001.pt"),
    "GRU": (GRURegressor, "gru_rul_fd001.pt"),
    "SimpleRNN": (SimpleRNNRegressor, "simple_rnn_fd001.pt"),
}
SKLEARN_MODELS = {
    "RandomForest": "random_forest_fd001.joblib",
    "LinearRegression": "linear_regression_fd001.joblib",
}


def get_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_scaler():
    return joblib.load(MODELS_DIR / SCALER_FILE)


def load_model(name, input_size):
    if name in TORCH_MODELS:
        cls, filename = TORCH_MODELS[name]
        device = get_device()
        model = cls(input_size=input_size)
        model.load_state_dict(torch.load(MODELS_DIR / filename, map_location=device))
        model.to(device)
        model.eval()
        return model
    if name in SKLEARN_MODELS:
        return joblib.load(MODELS_DIR / SKLEARN_MODELS[name])
    raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(MODEL_NAMES)}")


def predict(name, model, X, batch_size=1024):
    """X: array of shape (n, seq_len, n_features). Returns predicted RUL, shape (n,)."""
    if name in SKLEARN_MODELS:
        preds = model.predict(X.reshape(X.shape[0], -1))
    else:
        device = next(model.parameters()).device
        out = []
        with torch.no_grad():
            for i in range(0, len(X), batch_size):
                xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32).to(device)
                out.append(model(xb).cpu().numpy().reshape(-1))
        preds = np.concatenate(out) if out else np.array([])
    # RUL can't be negative
    return np.clip(preds, 0, None)
