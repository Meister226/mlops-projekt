import os
import shutil
from pathlib import Path

import mlflow
import yaml

KATALOG_DOCELOWY = Path("artefakty/model")
SCIEZKA_KONFIGURACJI = Path(__file__).resolve().parent.parent.parent / "config.yaml"


with open(SCIEZKA_KONFIGURACJI, encoding="utf-8") as plik:
    KONFIGURACJA = yaml.safe_load(plik)

# Zmienna środowiskowa ma pierwszeństwo przed wartością z pliku
MLFLOW_URI = os.getenv("MLFLOW_URI", KONFIGURACJA["mlflow"]["tracking_uri"])

NAZWA_MODELU = KONFIGURACJA["model"]["nazwa"]
ALIAS_MODELU = KONFIGURACJA["model"]["alias"]


def main() -> None:
    mlflow.set_tracking_uri(MLFLOW_URI)

    identyfikator = f"models:/{NAZWA_MODELU}@{ALIAS_MODELU}"
    print(f"Pobieranie modelu: {identyfikator}")

    # Usunięcie poprzedniej zawartości zapewnia powtarzalność eksportu.
    if KATALOG_DOCELOWY.exists():
        shutil.rmtree(KATALOG_DOCELOWY)
    KATALOG_DOCELOWY.parent.mkdir(parents=True, exist_ok=True)

    sciezka = mlflow.artifacts.download_artifacts(
        artifact_uri=identyfikator,
        dst_path=str(KATALOG_DOCELOWY.parent),
    )
    print(f"Model zapisano w katalogu: {sciezka}")


if __name__ == "__main__":
    main()
