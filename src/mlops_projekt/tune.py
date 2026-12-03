import os
from pathlib import Path

import optuna
import yaml
from optuna_integration.mlflow import MLflowCallback

from src.mlops_projekt.data import load_data, split_data
from src.mlops_projekt.evaluate import evaluate_model
from src.mlops_projekt.train import train_model

# Sciezka do pliku konfiguracyjnego w katalogu glownym projektu
SCIEZKA_KONFIGURACJI = Path(__file__).resolve().parent.parent.parent / "config.yaml"

# Wczytanie konfiguracji z pliku YAML
with open(SCIEZKA_KONFIGURACJI, "r", encoding="utf-8") as plik:
    config = yaml.safe_load(plik)

STORAGE = config["tuning"]["storage"]
STUDY_NAME = config["tuning"]["study_name"]
TRACKING_URI = os.getenv("MLFLOW_URI", config["mlflow"]["tracking_uri"])
N_TRIALS = config["tuning"]["n_trials"]
N_ESTIMATORS_MIN, N_ESTIMATORS_MAX = config["tuning"]["n_estimators_range"]
MAX_DEPTH_MIN, MAX_DEPTH_MAX = config["tuning"]["max_depth_range"]


def objective(trial, X_train, X_test, y_train, y_test):
    params = {
        "n_estimators": trial.suggest_int(
            "n_estimators", N_ESTIMATORS_MIN, N_ESTIMATORS_MAX
        ),
        "max_depth": trial.suggest_int("max_depth", MAX_DEPTH_MIN, MAX_DEPTH_MAX),
    }
    model = train_model(X_train, y_train, params)
    return evaluate_model(model, X_test, y_test)


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)

    mlflow_callback = MLflowCallback(
        tracking_uri=TRACKING_URI,
        metric_name="accuracy",
    )

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=STORAGE,
        direction="maximize",
        load_if_exists=True,
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(
        lambda trial: objective(trial, X_train, X_test, y_train, y_test),
        n_trials=N_TRIALS,
        callbacks=[mlflow_callback],
    )

    print(f"Najlepsze parametry: {study.best_params}")
    print(f"Najlepsza trafnosc: {study.best_value:.4f}")


if __name__ == "__main__":
    main()
