"""Write the engine-level split manifest for the audit fixture.

Usage:
    python -m scripts.make_split_manifest

Records exactly which engines are in train, validation and test, and stops
with an error if any engine is in both train and validation.
"""

import hashlib
import json
from pathlib import Path

from src.preprocess import SEQ_LEN, load_data, split_by_engine

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data"
OUT_PATH = BASE_DIR / "audit_fixture" / "split_manifest.json"

# Commit that introduced the engine-level split and the current results.
SOURCE_COMMIT = "b072d636423015bdaf2444aac4ca9b5ee7fb3665"
VAL_FRACTION = 0.2
SEED = 42


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def describe(df, source_file):
    cycles = df.groupby("unit").size()
    return {
        "source_file": source_file,
        "engine_count": int(len(cycles)),
        "window_count": int((cycles - SEQ_LEN + 1).clip(lower=0).sum()),
        "engine_ids": sorted(int(u) for u in cycles.index),
    }


def main():
    full_train = load_data(DATA_DIR / "train_FD001.txt")
    test_df = load_data(DATA_DIR / "test_FD001.txt")
    train_df, val_df = split_by_engine(full_train, VAL_FRACTION, SEED)

    train = describe(train_df, "data/train_FD001.txt")
    validation = describe(val_df, "data/train_FD001.txt")
    test = describe(test_df, "data/test_FD001.txt")

    # The model is scored on one window per test engine: its latest cycles.
    del test["window_count"]
    test["windows_scored_per_engine"] = 1

    overlap = sorted(set(train["engine_ids"]) & set(validation["engine_ids"]))
    if overlap:
        raise SystemExit(f"LEAKAGE: engines in both train and validation: {overlap}")

    all_ids = sorted(int(u) for u in full_train["unit"].unique())
    if sorted(train["engine_ids"] + validation["engine_ids"]) != all_ids:
        raise SystemExit("ERROR: some training engines are missing from the split")

    manifest = {
        "dataset": "NASA C-MAPSS FD001",
        "variant": "clean_control",
        "source_repo": "https://github.com/loveLaceLogic/aerospace-rul-prediction",
        "source_commit": SOURCE_COMMIT,
        "split_unit": "engine",
        "split_function": "src/preprocess.py::split_by_engine",
        "seed": SEED,
        "val_fraction": VAL_FRACTION,
        "window_length_cycles": SEQ_LEN,
        "id_note": (
            "train_FD001.txt and test_FD001.txt each number their engines 1-100. "
            "The same number in both files is a different engine, not leakage."
        ),
        "splits": {"train": train, "validation": validation, "test": test},
        "train_validation_overlap": overlap,
        "data_sha256": {
            name: sha256(DATA_DIR / name)
            for name in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt")
        },
    }

    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"Train engines:      {train['engine_count']}")
    print(f"Validation engines: {validation['engine_count']}")
    print(f"Test engines:       {test['engine_count']}")
    print(f"Engines in both train and validation: {len(overlap)}")
    print(f"Saved: {OUT_PATH.relative_to(BASE_DIR)}")


if __name__ == "__main__":
    main()