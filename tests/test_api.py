import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

# Zapewnienie importu modułu aplikacji niezależnie od katalogu uruchomienia `make test`
KATALOG_PROJEKTU = Path(__file__).resolve().parent.parent
if str(KATALOG_PROJEKTU) not in sys.path:
    sys.path.insert(0, str(KATALOG_PROJEKTU))

from src.mlops_projekt import api as api_module
from src.mlops_projekt.api import LICZBA_CECH, app

# Sposób uzyskiwania modelu w testach:
# W poniższych testach stosujemy podstawienie obiektu zastępczego (tzw. mock / atrapy modelu)
# bezpośrednio do `app.state.model` (oraz `app.state.klient_mlflow` dla `/model-info`),
# zamiast polegać na pełnym uruchomieniu `lifespan` w konstrukcji `with TestClient(app) as klient`.
#
# Dlaczego to podejście?
# 1. Zachowuje pełną niezależność testów od usług zewnętrznych (np. działającego serwera
#    MLflow lub zdalnego rejestru modeli), co jest kluczowe w środowiskach CI oraz podczas `make test`.
# 2. Zapewnia deterministyczne wyniki predykcji i metryk bez konieczności utrzymywania
#    testowych artefaktów w MLflow.
# (Alternatywnie, przy dostępnym MLflow można użyć `with TestClient(app) as klient:`, aby
# uruchomić prawdziwy cykl `lifespan` i załadować model z rejestru.)


class AtrapaModelu:
    """Prosty obiekt zastępczy udający wytrenowany klasyfikator scikit-learn."""

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([1 for _ in range(len(X))])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.array([[0.15, 0.85] for _ in range(len(X))])


class AtrapaWersjiModelu:
    def __init__(self, name: str, version: str, run_id: str) -> None:
        self.name = name
        self.version = version
        self.run_id = run_id


class AtrapaKlientaMLflow:
    def get_model_version_by_alias(self, name: str, alias: str) -> AtrapaWersjiModelu:
        return AtrapaWersjiModelu(name=name, version="4", run_id="test-run-id-123")

    def get_run(self, run_id: str):
        assert run_id == "test-run-id-123"
        return SimpleNamespace(
            data=SimpleNamespace(metrics={"accuracy": 0.94, "f1_score": 0.92})
        )


@pytest.fixture(autouse=True)
def przygotuj_stan_aplikacji():
    """Podstawia atrapę modelu i klienta MLflow w `app.state` oraz sprząta po każdym teście."""
    poprzedni_model = getattr(app.state, "model", None)
    poprzedni_klient = getattr(app.state, "klient_mlflow", None)

    app.state.model = AtrapaModelu()
    app.state.klient_mlflow = AtrapaKlientaMLflow()

    yield

    app.state.model = poprzedni_model
    app.state.klient_mlflow = poprzedni_klient


klient = TestClient(app)


def test_health():
    """Sprawdza odpowiedź punktu końcowego GET /health."""
    odpowiedz = klient.get("/health")

    assert odpowiedz.status_code == 200
    assert odpowiedz.json() == {"status": "ok", "model_zaladowany": True}


def test_poprawna_predykcja():
    """Sprawdza poprawną predykcję dla wektora cech o prawidłowej długości."""
    dane_wejsciowe = {"cechy": [0.5] * LICZBA_CECH}

    odpowiedz = klient.post("/predict", json=dane_wejsciowe)

    assert odpowiedz.status_code == 200
    payload = odpowiedz.json()
    assert payload["klasa"] == 1
    assert pytest.approx(payload["prawdopodobienstwo"], rel=1e-6) == 0.85


@pytest.mark.parametrize(
    "niepoprawne_dane",
    [
        {"cechy": [0.5] * max(0, LICZBA_CECH - 1)},  # za mało cech
        {"cechy": [0.5] * (LICZBA_CECH + 1)},  # za dużo cech
        {"cechy": ["nie_liczba"] * LICZBA_CECH},  # zły typ elementów
        {},  # brak wymaganego pola `cechy`
    ],
)
def test_odrzucenie_niepoprawnych_danych_422(niepoprawne_dane):
    """Sprawdza odrzucenie niepoprawnych danych wejściowych kodem HTTP 422."""
    odpowiedz = klient.post("/predict", json=niepoprawne_dane)

    assert odpowiedz.status_code == 422


def test_model_info():
    """Sprawdza zwracanie metadanych i metryk modelu przez GET /model-info."""
    odpowiedz = klient.get("/model-info")

    assert odpowiedz.status_code == 200
    payload = odpowiedz.json()
    assert payload["nazwa_modelu"] == api_module.NAZWA_MODELU
    assert payload["wersja"] == "4"
    assert payload["alias"] == api_module.ALIAS_MODELU
    assert payload["metryki"] == {"accuracy": 0.94, "f1_score": 0.92}
