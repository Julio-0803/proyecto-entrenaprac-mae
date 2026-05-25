"""
training.py
"""

import optuna
import xgboost as xgb
import mlflow
import mlflow.xgboost

import pandas as pd
import joblib

from sklearn.metrics import roc_auc_score

TARGET_COL = "target"


def _xy(df):

    X = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL]

    return X, y


def train_and_log(
    train_path,
    test_path,
    val_path,
    n_trials=20,
    experiment_name="cu_venta_e2e"
):

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    X_train, y_train = _xy(df_train)
    X_test, y_test = _xy(df_test)

    def objective(trial):

        params = {
            "n_estimators": trial.suggest_int(
                "n_estimators", 50, 300
            ),
            "max_depth": trial.suggest_int(
                "max_depth", 3, 10
            ),
            "learning_rate": trial.suggest_float(
                "learning_rate",
                1e-3,
                0.3,
                log=True
            ),
            "subsample": trial.suggest_float(
                "subsample",
                0.5,
                1.0
            ),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree",
                0.5,
                1.0
            ),
            "eval_metric": "logloss",
            "random_state": 123
        }

        model = xgb.XGBClassifier(**params)

        model.fit(X_train, y_train)

        preds = model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, preds)

        return auc

    study = optuna.create_study(
        direction="maximize"
    )

    study.optimize(objective, n_trials=n_trials)

    best_params = study.best_params

    best_params["eval_metric"] = "logloss"

    model = xgb.XGBClassifier(**best_params)

    model.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        model,
        "models/xgb_model.pkl"
    )

    mlflow.set_experiment(experiment_name)

    with mlflow.start_run() as run:

        mlflow.log_params(best_params)

        auc = roc_auc_score(
            y_test,
            model.predict_proba(X_test)[:, 1]
        )

        mlflow.log_metric("test_auc", auc)

        mlflow.xgboost.log_model(
            model,
            "model"
        )

        run_id = run.info.run_id

    return run_id, model