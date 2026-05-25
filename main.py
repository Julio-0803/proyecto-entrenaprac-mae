"""
main.py -- Orquestador principal del pipeline ML E2E
"""

from preprocessing import run_preprocessing
from training import train_and_log
from monitoring import run_monitoring, compute_recall_by_decile
from postprocessing import run_postprocessing, save_replica

import pandas as pd
import os

RAW_DATA_PATH = "data/raw"
PROCESSED_PATH = "data/processed"
POST_PATH = "data/postprocessed/output_tlv.csv"


def main():

    print("========== PREPROCESSING ==========")

    df_train, df_test, df_val, meta = run_preprocessing(
        RAW_DATA_PATH
    )

    print(meta)

    print("========== TRAINING ==========")

    run_id, model = train_and_log(
        train_path=f"{PROCESSED_PATH}/df_train.csv",
        test_path=f"{PROCESSED_PATH}/df_test.csv",
        val_path=f"{PROCESSED_PATH}/df_val.csv",
    )

    print(f"MLFlow Run ID: {run_id}")

    print("========== MONITORING ==========")

    df_val = pd.read_csv(f"{PROCESSED_PATH}/df_val.csv")

    drop_cols = ["target"]

    val_scores = model.predict_proba(
        df_val.drop(columns=drop_cols)
    )[:, 1]

    run_monitoring(
        df_train=df_train,
        df_val=df_val,
        val_scores=val_scores
    )

    recall_df = compute_recall_by_decile(
        df_val["target"],
        val_scores
    )

    print(recall_df)

    print("========== POSTPROCESSING ==========")

    df_resultado = run_postprocessing(
        val_scores,
        df_val,
        POST_PATH
    )

    save_replica(
        df_resultado,
        table="EC_OMNICANAL",
        partition="202412"
    )

    print("Pipeline completado correctamente")


if __name__ == "__main__":
    main()