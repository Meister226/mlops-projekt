Tytul projektu 99727

# Lab6
## Rozmiar obrazu Docker: wariant jednoetapowy vs wieloetapowy

| Wariant obrazu | Rozmiar obrazu (MB) | Uwagi |
| --- | --- | --- |
| Jednoetapowy (`Dockerfile` bez `multi-stage`) | `1.1 GB` | Zawiera narzut narzędzi budowania, cache `pip` oraz pośrednich warstw |
| Wieloetapowy (`builder` + `runtime` + `appuser`) | `900 MB` | Zawiera wyłącznie środowisko uruchomieniowe, zainstalowane pakiety oraz kod aplikacji |

**Źródło różnicy:** W wariancie wieloetapowym (`multi-stage build`) tymczasowe narzędzia kompilacji, pliki pośrednie oraz pamięć podręczna instalatora powstające podczas budowy zależności pozostają w etapie `builder` i nie trafiają do finalnego obrazu `runtime`. Do końcowego obrazu kopiowane są wyłącznie gotowe pakiety Pythona, plik `config.yaml` oraz kod źródłowy aplikacji uruchamiany na koncie nieuprzywilejowanym (`appuser`).