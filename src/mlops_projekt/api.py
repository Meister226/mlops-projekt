import os
from contextlib import asynccontextmanager
from pathlib import Path

import mlflow.sklearn
import numpy as np
import yaml
from fastapi import FastAPI, HTTPException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

from src.mlops_projekt import db

# Sciezka do pliku konfiguracyjnego w katalogu glownym projektu
SCIEZKA_KONFIGURACJI = Path(__file__).resolve().parent.parent.parent / "config.yaml"

# Wczytanie konfiguracji z pliku YAML
with open(SCIEZKA_KONFIGURACJI, "r", encoding="utf-8") as plik:
    config = yaml.safe_load(plik)

MLFLOW_URI = os.getenv("MLFLOW_URI", config["mlflow"]["tracking_uri"])
NAZWA_MODELU = config["model"]["nazwa"]
ALIAS_MODELU = config["model"]["alias"]
LICZBA_CECH = config["model"]["liczba_cech"]
ZRODLO_MODELU = os.getenv("ZRODLO_MODELU", "lokalne")
SCIEZKA_MODELU = os.getenv("SCIEZKA_MODELU", "artefakty")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Ładowanie modelu przy starcie aplikacji i sprzątanie przy zamknięciu."""
    if getattr(app.state, "model", None) is None:
        if ZRODLO_MODELU == "rejestr":
            mlflow.set_tracking_uri(MLFLOW_URI)
            identyfikator = f"models:/{NAZWA_MODELU}@{ALIAS_MODELU}"
        elif ZRODLO_MODELU == "lokalne":
            identyfikator = SCIEZKA_MODELU
        else:
            raise RuntimeError(
                f"Nieznane źródło modelu: {ZRODLO_MODELU}. "
                "Dozwolone wartości: lokalne, rejestr."
            )

        app.state.model = mlflow.sklearn.load_model(identyfikator)
        print(f"Model został pomyślnie załadowany ze źródła: {identyfikator}")

    # Konfiguracja bazy danych, jeśli środowisko ją udostępnia
    app.state.db_dsn = db.pobierz_dsn()
    if app.state.db_dsn:
        db.inicjalizuj_baze(app.state.db_dsn)
    else:
        print(
            "Ostrzeżenie: brak DATABASE_URL, historia predykcji nie będzie zapisywana"
        )

    try:
        yield
    finally:
        app.state.model = None
        app.state.db_dsn = None


class ZadaniePredykcji(BaseModel):
    cechy: list[float] = Field(
        ...,
        min_length=LICZBA_CECH,
        max_length=LICZBA_CECH,
        description="Wektor cech pojedynczej obserwacji",
    )


class OdpowiedzPredykcji(BaseModel):
    klasa: int = Field(description="Przewidziana etykieta klasy")
    prawdopodobienstwo: float = Field(
        ge=0.0,
        le=1.0,
        description="Prawdopodobienstwo przewidzianej klasy",
    )


class OdpowiedzInfoModelu(BaseModel):
    nazwa_modelu: str = Field(description="Nazwa zarejestrowanego modelu w MLflow")
    wersja: str = Field(description="Numer wersji modelu wskazywanej przez alias")
    alias: str = Field(description="Alias wskazujący wersję modelu")
    metryki: dict[str, float] = Field(
        default_factory=dict,
        description="Metryki jakości zapisane w uruchomieniu (run) MLflow",
    )


app = FastAPI(
    title="API projektu semestralnego",
    description="Serwowanie modelu klasyfikacyjnego z rejestru MLflow",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    model_zaladowany = getattr(app.state, "model", None) is not None
    return {"status": "ok", "model_zaladowany": model_zaladowany}


@app.post("/predict", response_model=OdpowiedzPredykcji)
def predict(zadanie: ZadaniePredykcji):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model nie jest załadowany")

    obserwacja = np.array(zadanie.cechy).reshape(1, -1)
    klasa = int(model.predict(obserwacja)[0])
    prawdopodobienstwa = model.predict_proba(obserwacja)[0]

    # Zapis predykcji do bazy, o ile baza jest skonfigurowana
    db_dsn = getattr(app.state, "db_dsn", None)
    if db_dsn:
        db.zapisz_predykcje(db_dsn, zadanie.cechy, klasa)

    return OdpowiedzPredykcji(
        klasa=klasa,
        prawdopodobienstwo=float(prawdopodobienstwa[klasa]),
    )


@app.get("/model-info", response_model=OdpowiedzInfoModelu)
def model_info():
    if getattr(app.state, "model", None) is None:
        raise HTTPException(status_code=503, detail="Model nie jest załadowany")

    klient: MlflowClient = getattr(app.state, "klient_mlflow", None) or MlflowClient(
        tracking_uri=MLFLOW_URI
    )

    try:
        wersja_modelu = klient.get_model_version_by_alias(NAZWA_MODELU, ALIAS_MODELU)
        uruchomienie = klient.get_run(wersja_modelu.run_id)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Nie udało się pobrać informacji o modelu z MLflow: {exc}",
        ) from exc

    metryki = {
        klucz: float(wartosc) for klucz, wartosc in uruchomienie.data.metrics.items()
    }

    return OdpowiedzInfoModelu(
        nazwa_modelu=wersja_modelu.name,
        wersja=str(wersja_modelu.version),
        alias=ALIAS_MODELU,
        metryki=metryki,
    )


@app.get("/history")
def historia(limit: int = 10):
    """Zwraca ostatnie predykcje zapisane w bazie danych."""
    if not app.state.db_dsn:
        raise HTTPException(
            status_code=503,
            detail="Baza danych nie jest skonfigurowana",
        )
    return {"rekordy": db.pobierz_historie(app.state.db_dsn, limit)}
