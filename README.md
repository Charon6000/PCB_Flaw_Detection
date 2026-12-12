# PCB Flaw Detection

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
| Model | TensorFlow 2.20 / Keras (transfer learning: EfficientNetB0, MobileNetV2) |
| Przetwarzanie obrazów i ocena | Pillow, OpenCV, NumPy, scikit-learn, matplotlib, seaborn |

## Struktura repozytorium

```
.
├── frontend/                     # interfejs użytkownika (Next.js / React)
├── models/                       # wytrenowane modele (m.in. MobileNetV2 .keras)
└── backend/
    ├── main.py                   # serwer Flask (endpoint do klasyfikacji)
    ├── classify_many.py          # klasyfikacja obrazów z katalogu tymczasowego
    ├── classification.py         # budowa i pierwsze trenowanie prostej sieci CNN
    ├── train.py                  # douczanie istniejącego modelu
    ├── check_prediction.py       # ocena modelu, macierz pomyłek
    ├── requirements.txt
    ├── models/                   # modele używane przez backend (model.h5, model1.h5)
    ├── image_prep/               # sortowanie danych, przygotowanie zbiorów, trening
    │   ├── sorting.py            # sortowanie plików do folderów klas
    │   ├── prepare_datasets.py   # tf.data: balansowanie klas, augmentacja
    │   ├── preparation.py
    │   ├── training.py           # trening i fine-tuning (EfficientNetB0)
    │   └── image_display.py      # podgląd obrazów ze zbioru
    ├── training/                 # eksperymenty treningowe i zwiększanie kontrastu
    │   ├── contrast.py
    │   ├── olo_init.py
    │   ├── olo_trening.py
    │   └── olo_ultimate.py       # MobileNetV2 na obrazach o zwiększonym kontraście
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

Serwer startuje domyślnie pod `http://127.0.0.1:5000`. Do działania potrzebny jest plik modelu `backend/models/model.h5` (jest w repozytorium).

### Frontend

Wymagany jest [Node.js](https://nodejs.org/) w wersji 20.9 lub nowszej.

```bash
cd frontend
npm install
npm run dev
```

Aplikacja będzie dostępna pod `http://localhost:3000`. Do produkcyjnego uruchomienia użyj `npm run build`, a następnie `npm run start`.

Frontend wysyła zdjęcia na adres `http://127.0.0.1:5000/`, więc backend musi działać, zanim klikniesz przesyłanie. Obie części uruchamiaj w osobnych terminalach.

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
| `500` | model nie zwrócił wyniku (`{"error": "no prediction returned"}`) |

Plik jest zapisywany tymczasowo w `backend/tempFiles/` i usuwany po klasyfikacji. Klucz odpowiedzi `opencircut` (bez „i”) jest zapisany tak w kodzie, więc frontend powinien go używać w tej formie.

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

Opcjonalnie `backend/training/contrast.py` tworzy kopię obrazów ze zwiększonym kontrastem (katalog `data/data_contrast`), co ułatwia modelowi dostrzeganie defektów.

## Trenowanie i ocena modelu

Wszystkie polecenia uruchamiaj z katalogu `backend`, ponieważ ścieżki do modeli i danych są względne.

| Cel | Polecenie | Efekt |
| --- | --- | --- |
| Utworzenie modelu bazowego | `python classification.py` | zapisuje `models/model.h5` (prosta sieć CNN) |
| Douczanie modelu | `python train.py` | doucza `models/model.h5` na `training_data` |
| Trening z transfer learningiem | `python image_prep/training.py` | trening głowicy i fine-tuning (EfficientNetB0) |
| Trening MobileNetV2 | `python training/olo_ultimate.py` | zapisuje `pcb_defect_classifier_mobilenetv2.keras` |
| Ocena modelu | `python check_prediction.py` | wyświetla macierz pomyłek |

Domyślne ustawienia są w skryptach (liczba epok, rozmiar obrazu 224×224, rozmiar batcha), więc dostosuj je do swojego sprzętu. Skrypty `train.py` i `check_prediction.py` zakładają zbiór w katalogu `training_data/` w `backend`, a pozostałe skrypty korzystają z `backend/data/`.

## Testy

```bash
cd backend
pytest tests
```

Testy sprawdzają m.in., że endpoint zwraca błąd `400` bez przesłanego pliku oraz że klasyfikator domyślnie nie sortuje wyników.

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
