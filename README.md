# PCB Flaw Detection

[![CI](https://github.com/Charon6000/PCB_Flaw_Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Charon6000/PCB_Flaw_Detection/actions/workflows/ci.yml)

Aplikacja webowa, która na podstawie zdjęcia płytki drukowanej (PCB) rozpoznaje rodzaj defektu za pomocą sieci neuronowej. Użytkownik wysyła obraz przez interfejs w React, a backend w Flasku zwraca prawdopodobieństwo każdej z sześciu klas wad.

## Spis treści

- [Rozpoznawane defekty](#rozpoznawane-defekty)
- [Stos technologiczny](#stos-technologiczny)
- [Struktura repozytorium](#struktura-repozytorium)
- [Uruchomienie](#uruchomienie)
- [API](#api)
- [Zbiór danych](#zbiór-danych)
- [Trenowanie i ocena modelu](#trenowanie-i-ocena-modelu)
- [Testy](#testy)
- [Analiza zbioru danych (SWOT)](#analiza-zbioru-danych-swot)

## Rozpoznawane defekty

Model klasyfikuje obraz do jednej z 6 kategorii (kolejność odpowiada indeksom wyjść modelu):

| Indeks | Klasa | Opis |
| --- | --- | --- |
| 0 | `mouse_bite` | wgryzienia w krawędzi ścieżki |
| 1 | `spur` | wypustki, nadmiarowa miedź przy ścieżce |
| 2 | `missing_hole` | brakujący otwór |
| 3 | `short` | zwarcie między ścieżkami |
| 4 | `open_circuit` | przerwany obwód |
| 5 | `spurious_copper` | zbędna miedź |

## Stos technologiczny

| Warstwa | Technologia |
| --- | --- |
| Frontend | React / Next.js, React-Bootstrap (katalog `frontend`) |
| Backend | Python, Flask, Flask-CORS |
| Model | TensorFlow 2.20 / Keras (prosta sieć CNN; skrypt z EfficientNetB0 w `image_prep/`) |
| Przetwarzanie obrazów i ocena | Pillow, NumPy, scikit-learn, matplotlib, seaborn |

## Struktura repozytorium

```
.
├── frontend/                     # interfejs użytkownika (Next.js / React)
├── models/                       # dodatkowe wytrenowane modele (nieużywane przez serwer)
└── backend/
    ├── main.py                   # serwer Flask (endpoint do klasyfikacji)
    ├── classifier.py             # klasyfikator: model ładowany raz, obraz czytany z pamięci
    ├── config.py                 # ścieżki, rozmiar wejścia, dozwolone rozszerzenia, CORS
    ├── classification.py         # budowa i pierwsze trenowanie prostej sieci CNN
    ├── train.py                  # douczanie istniejącego modelu
    ├── check_prediction.py       # ocena modelu, macierz pomyłek
    ├── requirements.txt          # zależności serwera
    ├── requirements-train.txt    # + zależności do trenowania i oceny
    ├── requirements-dev.txt      # + pytest
    ├── models/                   # model.h5 i labels.json (nazwy klas w kolejności wyjścia modelu)
    ├── image_prep/               # sortowanie danych, przygotowanie zbiorów, trening
    │   ├── sorting.py            # sortowanie plików do folderów klas
    │   ├── dataset.py            # wczytanie zbioru dla classification.py i train.py
    │   ├── prepare_datasets.py   # tf.data: balansowanie klas, augmentacja (EfficientNetB0)
    │   ├── preparation.py        # samodzielny skrypt treningowy EfficientNetB0
    │   ├── training.py           # trening i fine-tuning (EfficientNetB0)
    │   └── image_display.py      # podgląd obrazów ze zbioru
    └── tests/                    # testy pytest
```

## Uruchomienie

Aplikacja składa się z dwóch części: backendu (Flask) i frontendu (React).

### Backend

Wymagany jest Python 3 zgodny z TensorFlow 2.20.

```bash
cd backend
python -m venv venv

# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
flask --app main.py run
```

Serwer startuje domyślnie pod `http://127.0.0.1:5000`. Do działania potrzebny jest plik modelu `backend/models/model.h5` (jest w repozytorium). Model jest wczytywany raz przy starcie serwera, więc start trwa kilka sekund. Serwer można uruchomić z dowolnego katalogu.

Ustawienia przez zmienne środowiskowe: `PCB_MODEL_PATH` (ścieżka modelu), `PCB_MAX_UPLOAD_MB` (limit pliku, domyślnie 10), `PCB_CORS_ORIGINS` (dozwolone adresy frontendu, domyślnie `http://localhost:3000,http://127.0.0.1:3000`). Jeśli otwierasz frontend pod innym adresem, dopisz go do `PCB_CORS_ORIGINS`.

### Frontend

Wymagany jest [Node.js](https://nodejs.org/) w wersji 20.9 lub nowszej.

```bash
cd frontend
npm install
npm run dev
```

Aplikacja będzie dostępna pod `http://localhost:3000`. Do produkcyjnego uruchomienia użyj `npm run build`, a następnie `npm run start`.

Frontend wysyła zdjęcia na adres `http://127.0.0.1:5000/`, więc backend musi działać, zanim klikniesz przesyłanie. Aby użyć innego adresu backendu, skopiuj `frontend/.env.example` do `frontend/.env.local` i zmień `NEXT_PUBLIC_API_URL` (po zmianie zrestartuj `npm run dev`). Obie części uruchamiaj w osobnych terminalach.

## API

### `POST /`

Klasyfikuje przesłane zdjęcie PCB.

- **Content-Type:** `multipart/form-data`
- **Pole formularza:** `files` (plik `.jpg`, `.jpeg` lub `.png`)

Przykład:

```bash
curl -X POST http://127.0.0.1:5000/ -F "files=@plytka.jpg"
```

Odpowiedź `200 OK`: prawdopodobieństwa klas zaokrąglone do dwóch miejsc po przecinku.

```json
{
  "file_name": "plytka.jpg",
  "mouse_bite": 0.02,
  "spur": 0.05,
  "missing_hole": 0.01,
  "short": 0.88,
  "opencircut": 0.03,
  "spurious_copper": 0.01
}
```

| Kod | Znaczenie |
| --- | --- |
| `200` | klasyfikacja zakończona |
| `400` | brak przesłanego pliku (`{"error": "no file uploaded"}`) |
| `413` | plik większy niż limit |
| `415` | nieobsługiwane rozszerzenie (dozwolone: `.jpg`, `.jpeg`, `.png`) |
| `422` | plik nie jest poprawnym obrazem |
| `500` | błąd klasyfikacji |

Obraz jest przetwarzany w pamięci, bez zapisu na dysk. Klucz odpowiedzi `opencircut` (bez „i”) jest zapisany tak w kodzie, więc frontend powinien go używać w tej formie. Dodatkowo `GET /health` zwraca `{"status": "ok"}`.

## Zbiór danych

Projekt używa zbioru [PCB Defect Dataset](https://www.kaggle.com/datasets/norbertelter/pcb-defect-dataset/data) z Kaggle (wymagane konto, aby pobrać pliki). Dane nie są częścią repozytorium (patrz `.gitignore`).

Oczekiwana struktura po przygotowaniu danych:

```
backend/data/
├── training/
│   ├── 0_mouse_bite/
│   ├── 1_spur/
│   ├── 2_missing_hole/
│   ├── 3_short/
│   ├── 4_open_circuit/
│   └── 5_spurious_copper/
├── validation/   (te same podfoldery)
└── testing/      (te same podfoldery)
```

Zbiór źródłowy nie jest podzielony na kategorie. Pliki trzeba wrzucić do `backend/data/train_to_sort`, `val_to_sort` i `test_to_sort`, a następnie uruchomić skrypt, który przeniesie je do folderów klas na podstawie nazw plików:

```bash
cd backend/image_prep
python sorting.py
```

## Trenowanie i ocena modelu

Wszystkie polecenia uruchamiaj z katalogu `backend`, ponieważ ścieżki do modeli i danych są względne.

Do trenowania zainstaluj `pip install -r requirements-train.txt`.

| Cel | Polecenie | Efekt |
| --- | --- | --- |
| Utworzenie modelu bazowego | `python classification.py [katalog]` | zapisuje `models/model.h5` (prosta sieć CNN) |
| Douczanie modelu | `python train.py [katalog] [epoki]` | doucza `models/model.h5` (domyślnie 20 epok) |
| Trening z transfer learningiem | `python image_prep/training.py` | trening głowicy i fine-tuning (EfficientNetB0) |
| Ocena modelu | `python check_prediction.py [katalog]` | wypisuje trafność i rysuje macierz pomyłek |

Domyślnym katalogiem danych dla `classification.py` i `train.py` jest `backend/training_data/` (foldery klas jak wyżej, obrazy są dzielone 80/20 na trening i walidację), a dla `check_prediction.py` `backend/data/testing/`. Kolejność klas w `models/labels.json` musi odpowiadać kolejności wyjść modelu, czyli alfabetycznej kolejności folderów klas.

## Testy

```bash
cd backend
pip install -r requirements-dev.txt
pytest tests
```

Testy sprawdzają walidację żądań (`400`, `415`, `422`), format odpowiedzi oraz klasyfikator. Test z prawdziwym modelem uruchamia się, gdy `models/model.h5` istnieje.

## Analiza zbioru danych (SWOT)

**Mocne strony**
- wysoka jakość obrazów, które można skalować
- różnorodność defektów
- popularny format JPG i duża liczba plików
- darmowy dostęp po zalogowaniu

**Słabe strony**
- pliki zajmują dużo miejsca
- obrazy bez efektów ułatwiających widoczność defektów, więc trzeba je modyfikować (np. kontrast)
- dane nie są posortowane na kategorie
- część zdjęć zawiera więcej niż jeden defekt, co może mylić model
- trudne do wykrycia klasy: `mouse_bite` i `open_circuit`

**Szanse**
- łatwa aktualizacja i rozszerzanie zbioru o nowe przypadki

**Zagrożenia**
- możliwe nałożenie licencji lub zawieszenie dostępu do plików przez autora zbioru
