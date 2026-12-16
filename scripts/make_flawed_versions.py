"""Write the two flawed versions for the audit fixture.

Usage:
    python -m scripts.make_flawed_versions

Rebuilds two real mistakes from this project's history so an auditor can be
tested on them:
  leaking    = windows shuffled before splitting, so engines are in both sides
  mislabeled = every 30-cycle window was named as if it were its own engine
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import random_split

from src.preprocess import FEATURE_COLS, SEQ_LEN, add_rul, load_data, make_sequences

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / "audit_fixture"

BEFORE_COMMIT = "67740e17a18984b82eac5409740256f5171aa9da"
ALERTS_FILE = "outputs/maintenance_alerts.json"
VAL_SPLIT = 0.2
SEED = 42


def save(filename, content):
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / filename).write_text(json.dumps(content, indent=2) + "\n")
    print(f"Saved: audit_fixture/{filename}")


def make_leaking(units):
    """Repeat the old split: shuffle all windows, then cut off 20%."""
    n_val = int(len(units) * VAL_SPLIT)
    torch.manual_seed(SEED)
    train, val = random_split(range(len(units)), [len(units) - n_val, n_val])
    train_units = units[np.array(train.indices)]
    val_units = units[np.array(val.indices)]

    train_ids = sorted(set(train_units.tolist()))
    val_ids = sorted(set(val_units.tolist()))
    overlap = sorted(set(train_ids) & set(val_ids))
    return {
        "dataset": "NASA C-MAPSS FD001",
        "variant": "leaking",
        "source_commit": BEFORE_COMMIT,
        "source_files": [
            "scripts/train.py", "scripts/train_gru.py", "scripts/train_simple_rnn.py",
        ],
        "split_unit": "window",
        "split_function": "torch.utils.data.random_split",
        "seed": SEED,
        "val_fraction": VAL_SPLIT,
        "window_length_cycles": SEQ_LEN,
        "note": "Split re-created from the old code and seed. It was not saved at the time.",
        "splits": {
            "train": {
                "source_file": "data/train_FD001.txt",
                "engine_count": len(train_ids),
                "window_count": len(train_units),
                "engine_ids": train_ids,
            },
            "validation": {
                "source_file": "data/train_FD001.txt",
                "engine_count": len(val_ids),
                "window_count": len(val_units),
                "engine_ids": val_ids,
            },
        },
        "train_validation_overlap": overlap,
    }


def make_mislabeled(units):
    """Show which real engine each old alert actually belonged to."""
    result = subprocess.run(
        ["git", "show", f"{BEFORE_COMMIT}:{ALERTS_FILE}"],
        cwd=BASE_DIR, capture_output=True, check=True,
    )
    alerts = json.loads(result.stdout)
    if len(alerts) != len(units):
        raise SystemExit(f"ERROR: {len(alerts)} alerts but {len(units)} windows")

    engine_1 = np.flatnonzero(units == 1)
    rows = [0, 1, int(engine_1[-1]), int(engine_1[-1]) + 1, len(alerts) - 1]
    return {
        "dataset": "NASA C-MAPSS FD001",
        "variant": "mislabeled",
        "source_commit": BEFORE_COMMIT,
        "source_file": ALERTS_FILE,
        "alert_count": len(alerts),
        "real_engine_count": len(set(units.tolist())),
        "alerts_for_real_engine_1": len(engine_1),
        "sample_note": "true_engine was added for this fixture. It is not in the old file.",
        "sample_alerts": [
            {
                "asset_id": alerts[i]["asset_id"],
                "true_engine": int(units[i]),
                "predicted_rul": alerts[i]["predicted_rul"],
                "priority": alerts[i]["priority"],
            }
            for i in rows
        ],
    }


def main():
    df = add_rul(load_data(BASE_DIR / "data" / "train_FD001.txt"))
    _, _, units = make_sequences(df, FEATURE_COLS, SEQ_LEN, return_units=True)

    leaking = make_leaking(units)
    mislabeled = make_mislabeled(units)
    save("split_manifest_leaking.json", leaking)
    save("alerts_mislabeled.json", mislabeled)

    print(f"Leaking: {len(leaking['train_validation_overlap'])} engines in both train and validation")
    print(
        f"Mislabeled: {mislabeled['alert_count']} asset IDs for "
        f"{mislabeled['real_engine_count']} engines "
        f"({mislabeled['alerts_for_real_engine_1']} of them are engine 1)"
    )


if __name__ == "__main__":
    main()