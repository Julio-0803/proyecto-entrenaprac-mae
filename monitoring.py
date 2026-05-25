"""
monitoring.py
"""

import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score


def calculate_psi(expected, actual, buckets=10):

    expected_percents = np.histogram(
        expected,
        buckets
    )[0] / len(expected)

    actual_percents = np.histogram(
        actual,
        buckets
    )[0] / len(actual)

    psi_value = np.sum(
        (
            expected_percents - actual_percents
        ) * np.log(
            (expected_percents + 1e-6) /
            (actual_percents + 1e-6)
        )
    )

    return psi_value


def psi_flag(psi):

    if psi < 0.10:
        return "OK"

    elif psi < 0.25:
        return "WARN"

    return "ALERT"


def run_monitoring(
    df_train,
    df_val,
    val_scores
):

    train_scores = np.random.rand(len(df_train))

    psi = calculate_psi(
        train_scores,
        val_scores
    )

    auc = roc_auc_score(
        df_val["target"],
        val_scores
    )

    print(f"PSI: {psi}")
    print(f"PSI FLAG: {psi_flag(psi)}")
    print(f"AUC: {auc}")

    metrics = pd.DataFrame({
        "psi": [psi],
        "psi_flag": [psi_flag(psi)],
        "auc": [auc]
    })

    metrics.to_csv(
        "data/monitoring/metrics.csv",
        index=False
    )

    return metrics


def compute_recall_by_decile(
    y_true,
    scores,
    n_deciles=10
):

    df = pd.DataFrame({
        "target": y_true,
        "score": scores
    })

    df["decil"] = pd.qcut(
        df["score"],
        q=n_deciles,
        labels=False
    )

    result = []

    total_positives = df["target"].sum()

    for decil in sorted(df["decil"].unique()):

        subset = df[df["decil"] >= decil]

        recall = (
            subset["target"].sum()
            / total_positives
        )

        result.append({
            "decil": decil,
            "recall": recall
        })

    return pd.DataFrame(result)