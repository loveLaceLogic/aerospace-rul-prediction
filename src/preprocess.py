"""Data loading and preprocessing for NASA C-MAPSS FD001."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

FEATURE_COLS = ["op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SEQ_LEN = 30
RUL_CAP = 130


def load_data(path):
    """Read a C-MAPSS train/test file into a DataFrame with named columns."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.dropna(axis=1)

    cols = ["unit", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
    df.columns = cols
    return df


def add_rul(df):
    """Training data only: RUL = cycles remaining until that engine's last recorded cycle."""
    max_cycle = df.groupby("unit")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycle, on="unit")
    df["rul"] = df["max_cycle"] - df["cycle"]
    return df.drop(columns=["max_cycle"])


def scale_features(df, feature_cols, scaler=None):
    """Standardize features.

    scaler=None  -> fit a new scaler on df (use for TRAINING data only).
    scaler=given -> reuse the trained scaler (use for validation, test and inference).
    """
    df = df.copy()
    if scaler is None:
        scaler = StandardScaler()
        df[feature_cols] = scaler.fit_transform(df[feature_cols])
    else:
        df[feature_cols] = scaler.transform(df[feature_cols])
    return df, scaler


def split_by_engine(df, val_fraction=0.2, seed=42):
    """Split by engine ID so no engine appears in both train and validation.

    Splitting individual windows instead would leak: overlapping windows from the
    same engine would land on both sides and make validation scores look too good.
    """
    units = np.array(sorted(df["unit"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(units)
    n_val = max(1, int(round(len(units) * val_fraction)))
    val_units = set(units[:n_val].tolist())
    train_df = df[~df["unit"].isin(val_units)].copy()
    val_df = df[df["unit"].isin(val_units)].copy()
    return train_df, val_df


def make_sequences(df, feature_cols, seq_len=SEQ_LEN, rul_cap=RUL_CAP, return_units=False):
    """Every sliding window of length seq_len, labelled with the (capped) RUL at its last cycle."""
    X, y, units = [], [], []

    for unit_id, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        if len(g) < seq_len:
            continue
        feats = g[feature_cols].values
        rul = np.clip(g["rul"].values, 0, rul_cap)

        for i in range(len(g) - seq_len + 1):
            X.append(feats[i : i + seq_len])
            y.append(rul[i + seq_len - 1])
            units.append(unit_id)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    if return_units:
        return X, y, np.array(units)
    return X, y


def last_windows(df, feature_cols, seq_len=SEQ_LEN):
    """One window per engine: its most recent seq_len cycles.

    This is what a maintenance system actually sees: the latest data for each engine.
    Engines with fewer than seq_len cycles are padded by repeating their first row.
    """
    X, units, last_cycles = [], [], []
    for unit_id, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        feats = g[feature_cols].values
        if len(feats) < seq_len:
            pad = np.repeat(feats[:1], seq_len - len(feats), axis=0)
            feats = np.vstack([pad, feats])
        X.append(feats[-seq_len:])
        units.append(unit_id)
        last_cycles.append(int(g["cycle"].iloc[-1]))
    return np.array(X, dtype=np.float32), np.array(units), np.array(last_cycles)


def load_test_truth(path):
    """RUL_FD001.txt: the true RUL at the last cycle of each test engine, in engine order."""
    return pd.read_csv(path, sep=r"\s+", header=None)[0].values.astype(np.float32)
