"""Write the pinned before/after results for the audit fixture.

Usage:
    python -m scripts.make_pinned_results

Reads the saved outputs from two exact commits, so the numbers cannot drift:
  before = the flawed version, after = the corrected version.
"""

import json
import subprocess
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_PATH = BASE_DIR / "audit_fixture" / "pinned_results.json"

BEFORE_COMMIT = "67740e17a18984b82eac5409740256f5171aa9da"
AFTER_COMMIT = "b072d636423015bdaf2444aac4ca9b5ee7fb3665"
ALERTS_FILE = "outputs/maintenance_alerts.json"
RESULTS_FILE = "outputs/results_fd001.json"
REAL_ENGINES = 100


def read_json_at(commit, path):
    """Read a JSON file exactly as it was at a given commit."""
    result = subprocess.run(
        ["git", "show", f"{commit}:{path}"],
        cwd=BASE_DIR, capture_output=True, check=True,
    )
    return json.loads(result.stdout)


def summarize_alerts(commit):
    alerts = read_json_at(commit, ALERTS_FILE)
    asset_ids = {a["asset_id"] for a in alerts}
    high = sum(a["priority"] == "HIGH" for a in alerts)
    return {
        "commit": commit,
        "source_file": ALERTS_FILE,
        "alert_count": len(alerts),
        "distinct_asset_ids": len(asset_ids),
        "real_engine_count": REAL_ENGINES,
        "high_priority_count": high,
        "high_priority_percent": round(100 * high / len(alerts), 1),
        "one_alert_per_engine": len(alerts) == len(asset_ids) == REAL_ENGINES,
    }


def main():
    before = summarize_alerts(BEFORE_COMMIT)
    after = summarize_alerts(AFTER_COMMIT)
    metrics = read_json_at(AFTER_COMMIT, RESULTS_FILE)

    pinned = {
        "dataset": "NASA C-MAPSS FD001",
        "source_repo": "https://github.com/loveLaceLogic/aerospace-rul-prediction",
        "scenario_assumptions": {
            "late_prediction_threshold_cycles": 20,
            "late_prediction_rule": "predicted RUL - true RUL > 20 cycles",
            "note": (
                "Illustrative assumption, not derived from maintenance cost data. "
                "Late predictions are treated as costlier than early ones."
            ),
        },
        "model_metrics": {
            "commit": AFTER_COMMIT,
            "source_file": RESULTS_FILE,
            "evaluated_on": metrics["dataset"],
            "true_rul_capped_at": metrics["true_rul_capped_at"],
            "results": metrics["results"],
        },
        "alerts": {
            "before": before,
            "after": after,
            "note": (
                "Before: alerts came from the training file, one per 30-cycle window. "
                "After: alerts come from the test file, one per engine. "
                "The engines, models and priority cutoffs also changed, so compare "
                "the counting method, not the drop in HIGH alerts."
            ),
        },
        "before_model_metrics": None,
        "before_model_metrics_note": "No model metrics file was saved at the before commit.",
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(pinned, indent=2) + "\n")

    for name, row in (("Before", before), ("After", after)):
        print(
            f"{name}: {row['alert_count']} alerts for {REAL_ENGINES} engines, "
            f"{row['high_priority_percent']}% HIGH, "
            f"one per engine: {row['one_alert_per_engine']}"
        )
    print(f"Models pinned: {len(metrics['results'])}")
    print(f"Saved: {OUT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()