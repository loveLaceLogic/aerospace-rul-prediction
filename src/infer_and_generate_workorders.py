"""Generate one maintenance alert per engine from its latest sensor data.

Usage:
    python -m src.infer_and_generate_workorders --model LSTM

Uses the held-out TEST engines (data/test_FD001.txt), which the models never
saw in training. Each engine's most recent 30 cycles go to the model, and the
predicted RUL is mapped to a priority by the rules in src/maintenance.py.

Prints ONLY the JSON list to stdout so the Spring Boot API can pass it straight
to the dashboard. Progress messages go to stderr.
"""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from src.maintenance import priority_for
from src.predictors import MODEL_NAMES, load_model, load_scaler, predict
from src.preprocess import FEATURE_COLS, SEQ_LEN, last_windows, load_data, scale_features

BASE_DIR = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="LSTM", choices=MODEL_NAMES)
    args = parser.parse_args()

    scaler = load_scaler()  # the scaler fitted during training, never refit here
    df = load_data(BASE_DIR / "data" / "test_FD001.txt")
    df, _ = scale_features(df, FEATURE_COLS, scaler=scaler)
    X, units, last_cycles = last_windows(df, FEATURE_COLS, SEQ_LEN)

    model = load_model(args.model, input_size=len(FEATURE_COLS))
    preds = predict(args.model, model, X)

    timestamp = datetime.now(UTC).isoformat()
    alerts = []
    for unit, cycle, rul in zip(units, last_cycles, preds):
        priority, action = priority_for(float(rul))
        alerts.append(
            {
                "asset_id": f"ENGINE_{int(unit)}",
                "cycles_observed": int(cycle),
                "predicted_rul": round(float(rul), 2),
                "maintenance_type": "Predictive",
                "priority": priority,
                "recommended_action": action,
                "model": args.model,
                "timestamp": timestamp,
            }
        )

    out_path = BASE_DIR / "outputs" / "maintenance_alerts.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(alerts, indent=2))

    print(json.dumps(alerts))
    print(f"Saved {len(alerts)} engine alerts to {out_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
