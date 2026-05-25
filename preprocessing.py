"""
preprocessing.py
"""

import pandas as pd
import numpy as np
import glob
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TEST_SIZE = 0.30
RANDOM_STATE = 123
NAN_THRESHOLD = 80

TARGET_COL = "target"

DROP_COLS = [
    "partition",
    "key_value",
    "fch_creacion"
]


def load_multiple_csv(path):

    files = glob.glob(f"{path}/*.csv")

    dfs = []

    for file in files:
        print(f"Leyendo: {file}")

        df = pd.read_csv(file)

        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)


def run_preprocessing(data_path, nan_threshold=NAN_THRESHOLD):

    os.makedirs("data/processed", exist_ok=True)

    df = load_multiple_csv(data_path)

    print("Shape inicial:", df.shape)

    cols_drop_nan = [
        c for c in df.columns
        if df[c].isna().mean() * 100 > nan_threshold
    ]

    df.drop(columns=cols_drop_nan, inplace=True)

    for col in DROP_COLS:
        if col in df.columns:
            df.drop(columns=col, inplace=True)

    categorical_cols = df.select_dtypes(
        include=["object"]
    ).columns.tolist()

    categorical_cols = [
        c for c in categorical_cols
        if c != TARGET_COL
    ]

    numeric_cols = df.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    if TARGET_COL in numeric_cols:
        numeric_cols.remove(TARGET_COL)

    for col in numeric_cols:
        df[col] = df[col].fillna(
            df[col].median()
        )

    for col in categorical_cols:

        df[col] = df[col].fillna("UNKNOWN")

        le = LabelEncoder()

        df[col] = le.fit_transform(df[col].astype(str))

    df[TARGET_COL] = df[TARGET_COL].astype(int)

    df_train, df_temp = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COL]
    )

    df_test, df_val = train_test_split(
        df_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=df_temp[TARGET_COL]
    )

    df_train.to_csv(
        "data/processed/df_train.csv",
        index=False
    )

    df_test.to_csv(
        "data/processed/df_test.csv",
        index=False
    )

    df_val.to_csv(
        "data/processed/df_val.csv",
        index=False
    )

    metadata = {
        "shape": df.shape,
        "dropped_nan_cols": cols_drop_nan,
        "categorical_cols": categorical_cols,
        "numeric_cols": numeric_cols
    }

    return df_train, df_test, df_val, metadata