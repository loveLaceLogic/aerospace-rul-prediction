"""Train all five RUL models on NASA C-MAPSS FD001.

Usage:
    python -m scripts.train                 # train all five models
    python -m scripts.train --model LSTM    # train just one

What this does differently from a naive setup:
  * Splits train/validation BY ENGINE, so no engine is in both (prevents leakage).
  * Fits the feature scaler on training engines only, then saves it so that
    validation, test and inference all reuse the exact same scaling.
  * Keeps the deep-learning checkpoint with the best validation RMSE.
"""

import argparse
import json
import random
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from torch.utils.data import DataLoader, TensorDataset

from src.predictors import (
    MODEL_NAMES,
    MODELS_DIR,
    SCALER_FILE,
    SKLEARN_MODELS,
    TORCH_MODELS,
    get_device,
)
from src.preprocess import (
    FEATURE_COLS,
    RUL_CAP,
    SEQ_LEN,
    add_rul,
    load_data,
    make_sequences,
    scale_features,
    split_by_engine,
)

BASE_DIR = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = BASE_DIR / "outputs"

BATCH_SIZE = 128
EPOCHS = 30
LEARNING_RATE = 1e-3
VAL_FRACTION = 0.2
SEED = 42


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def rmse(pred, true):
    return float(np.sqrt(np.mean((np.asarray(pred) - np.asarray(true)) ** 2)))


def train_torch(name, X_tr, y_tr, X_val, y_val):
    cls, filename = TORCH_MODELS[name]
    device = get_device()
    model = cls(input_size=X_tr.shape[2]).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_tr), torch.tensor(y_tr).unsqueeze(1)),
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    X_val_t = torch.tensor(X_val).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_rmse, best_state = float("inf"), None
    history = {"train_rmse": [], "val_rmse": []}

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            total += loss.item() * xb.size(0)
        train_rmse = (total / len(train_loader.dataset)) ** 0.5

        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).cpu().numpy().reshape(-1)
        val_rmse = rmse(val_pred, y_val)

        history["train_rmse"].append(train_rmse)
        history["val_rmse"].append(val_rmse)
        print(f"  {name} epoch {epoch:02d} | train RMSE {train_rmse:6.2f} | val RMSE {val_rmse:6.2f}")

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    torch.save(best_state, MODELS_DIR / filename)
    return best_rmse, history


def train_sklearn(name, X_tr, y_tr, X_val, y_val):
    if name == "RandomForest":
        model = RandomForestRegressor(n_estimators=100, random_state=SEED, n_jobs=-1)
    else:
        model = LinearRegression()
    model.fit(X_tr.reshape(len(X_tr), -1), y_tr)
    val_rmse = rmse(model.predict(X_val.reshape(len(X_val), -1)), y_val)
    joblib.dump(model, MODELS_DIR / SKLEARN_MODELS[name])
    return val_rmse


def save_curve(name, history):
    plt.figure(figsize=(10, 5))
    plt.plot(range(1, len(history["train_rmse"]) + 1), history["train_rmse"], label="Train RMSE")
    plt.plot(range(1, len(history["val_rmse"]) + 1), history["val_rmse"], label="Validation RMSE")
    plt.xlabel("Epoch")
    plt.ylabel("RMSE (cycles)")
    plt.title(f"{name} training on FD001 (engine-level validation split)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"training_curve_{name.lower()}.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODEL_NAMES, help="Train only this model")
    args = parser.parse_args()
    names = [args.model] if args.model else MODEL_NAMES

    set_seed(SEED)
    MODELS_DIR.mkdir(exist_ok=True)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    print("Using device:", get_device())

    df = add_rul(load_data(BASE_DIR / "data" / "train_FD001.txt"))
    train_df, val_df = split_by_engine(df, VAL_FRACTION, SEED)
    print(f"Engines: {train_df['unit'].nunique()} train / {val_df['unit'].nunique()} validation")

    # Fit the scaler on training engines ONLY, then reuse it everywhere.
    train_df, scaler = scale_features(train_df, FEATURE_COLS)
    val_df, _ = scale_features(val_df, FEATURE_COLS, scaler=scaler)
    joblib.dump(scaler, MODELS_DIR / SCALER_FILE)

    X_tr, y_tr = make_sequences(train_df, FEATURE_COLS, SEQ_LEN, RUL_CAP)
    X_val, y_val = make_sequences(val_df, FEATURE_COLS, SEQ_LEN, RUL_CAP)
    print(f"Windows: {len(X_tr)} train / {len(X_val)} validation\n")

    val_results = {}
    for name in names:
        set_seed(SEED)
        print(f"Training {name}...")
        if name in TORCH_MODELS:
            val_rmse, history = train_torch(name, X_tr, y_tr, X_val, y_val)
            save_curve(name, history)
        else:
            val_rmse = train_sklearn(name, X_tr, y_tr, X_val, y_val)
        val_results[name] = round(val_rmse, 2)
        print(f"  {name} best validation RMSE: {val_rmse:.2f} cycles\n")

    meta = {
        "dataset": "FD001",
        "seq_len": SEQ_LEN,
        "rul_cap": RUL_CAP,
        "feature_cols": FEATURE_COLS,
        "split": f"by engine, {int(VAL_FRACTION * 100)}% of engines held out, seed {SEED}",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "scaler_file": SCALER_FILE,
        "validation_rmse": val_results,
    }
    meta_path = MODELS_DIR / "meta_fd001.json"
    if meta_path.exists() and args.model:
        old = json.loads(meta_path.read_text())
        old.get("validation_rmse", {}).update(val_results)
        meta["validation_rmse"] = old.get("validation_rmse", val_results)
    meta_path.write_text(json.dumps(meta, indent=2))

    print("Validation RMSE (cycles):")
    for name, value in val_results.items():
        print(f"  {name:<17} {value}")
    print("\nNext step: python -m scripts.evaluate")


if __name__ == "__main__":
    main()
