"""Evaluate all trained models on the held-out NASA FD001 TEST set.

Usage:
    python -m scripts.evaluate

For each of the 100 test engines, the model sees only that engine's most
recent 30 cycles and predicts its RUL. Predictions are compared with the
official answers in data/RUL_FD001.txt.

Reports, per model:
  * RMSE (cycles): lower is better. True RUL is capped at 130, matching training
    and the common convention in C-MAPSS papers.
  * NASA score: the asymmetric PHM08 scoring function. Predicting failure too LATE
    (overestimating RUL) is penalised more than too early. Lower is better.

Writes outputs/results_fd001.json and prints a Markdown table for the README.
"""

import json
from pathlib import Path

import numpy as np

from src.predictors import MODEL_NAMES, MODELS_DIR, load_model, load_scaler, predict
from src.preprocess import (
    FEATURE_COLS,
    RUL_CAP,
    SEQ_LEN,
    last_windows,
    load_data,
    load_test_truth,
    scale_features,
)

BASE_DIR = Path(__file__).resolve().parents[1]


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def nasa_score(pred, true):
    d = pred - true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def main():
    scaler = load_scaler()
    test_df = load_data(BASE_DIR / "data" / "test_FD001.txt")
    test_df, _ = scale_features(test_df, FEATURE_COLS, scaler=scaler)
    X_test, units, _ = last_windows(test_df, FEATURE_COLS, SEQ_LEN)

    true_rul = load_test_truth(BASE_DIR / "data" / "RUL_FD001.txt")
    assert len(true_rul) == len(units), "RUL_FD001.txt must have one line per test engine"
    true_capped = np.minimum(true_rul, RUL_CAP)

    meta_path = MODELS_DIR / "meta_fd001.json"
    val_rmse = json.loads(meta_path.read_text()).get("validation_rmse", {}) if meta_path.exists() else {}

    results = {}
    for name in MODEL_NAMES:
        try:
            model = load_model(name, input_size=len(FEATURE_COLS))
        except FileNotFoundError:
            print(f"Skipping {name}: no saved model (run python -m scripts.train)")
            continue
        pred = predict(name, model, X_test)
        results[name] = {
            "test_rmse": round(rmse(pred, true_capped), 2),
            "test_nasa_score": round(nasa_score(pred, true_capped), 1),
            "validation_rmse": val_rmse.get(name),
            "late_predictions_over_20_cycles": int(np.sum(pred - true_capped > 20)),
        }

    out = {
        "dataset": "FD001 test set (100 engines)",
        "true_rul_capped_at": RUL_CAP,
        "results": results,
    }
    out_path = BASE_DIR / "outputs" / "results_fd001.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2))

    print("\nPaste this table into README.md under '# 📊 Results':\n")
    print("| Model | Validation RMSE | Test RMSE | NASA Score | Late by >20 cycles |")
    print("|-------|-----------------|-----------|------------|--------------------|")
    for name, r in sorted(results.items(), key=lambda kv: kv[1]["test_rmse"]):
        print(
            f"| {name} | {r['validation_rmse']} | {r['test_rmse']} | "
            f"{r['test_nasa_score']} | {r['late_predictions_over_20_cycles']} / 100 |"
        )
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
