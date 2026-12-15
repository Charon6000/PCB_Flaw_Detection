# PCB Flaw Detection

[![CI](https://github.com/Charon6000/PCB_Flaw_Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Charon6000/PCB_Flaw_Detection/actions/workflows/ci.yml)

Aplikacja webowa, która na podstawie zdjęcia płytki drukowanej (PCB) rozpoznaje rodzaj defektu za pomocą sieci neuronowej. Użytkownik wysyła obraz przez interfejs w React, a backend w Flasku zwraca prawdopodobieństwo każdej z sześciu klas wad.

> **Status: work in progress.** W pełni funkcjonalny interfejs, ale z uwagi na używanie przestarzałej już dzisiaj biblioteki tensorflow-keras konieczne jest przepisanie częsci kodu żródłowego innej biblioteki. W tym momencie trwają prace nad przejściem na biblioteke PyTorch.

## Spis treści

- [Rozpoznawane defekty](#rozpoznawane-defekty)
- [Stos technologiczny](#stos-technologiczny)
- [Struktura repozytorium](#struktura-repozytorium)
- [Uruchomienie](#uruchomienie)
- [API](#api)
- [Zbiór danych](#zbiór-danych)
- [Modele](#modele)
- [Trenowanie i ocena modelu](#trenowanie-i-ocena-modelu)
- [Grad-CAM](#grad-cam)
- [Trenowanie na GPU](#trenowanie-na-gpu)
- [Testy](#testy)
- [Ograniczenia](#ograniczenia)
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
| Model | TensorFlow 2.20 / Keras (własna sieć CNN, porównanie z MobileNetV2, mapy Grad-CAM) |
| Przetwarzanie obrazów i ocena | Pillow, NumPy, scikit-learn, matplotlib, seaborn |

## Struktura repozytorium

```
.
├── frontend/                     # interfejs użytkownika (Next.js / React)
└── backend/
    ├── main.py                   # serwer Flask (endpoint do klasyfikacji)
    ├── classifier.py             # klasyfikator: modele ładowane leniwie i trzymane w pamięci, obraz czytany z pamięci
    ├── registry.py               # lista modeli do wyboru (models/models.json)
    ├── config.py                 # ścieżki, rozmiar wejścia, dozwolone rozszerzenia, CORS
    ├── classification.py         # architektury (własna CNN, MobileNetV2) i trenowanie od zera
    ├── train.py                  # douczanie istniejącego modelu, trening na GPU
    ├── check_prediction.py       # ocena modeli, macierz pomyłek, porównanie dwóch modeli
    ├── gradcam.py                # mapy ciepła Grad-CAM (co zdecydowało o klasie)
    ├── requirements.txt          # zależności serwera
    ├── requirements-train.txt    # + zależności do trenowania i oceny
    ├── requirements-dev.txt      # + pytest
    ├── models/                   # modele .h5, models.json (lista modeli w aplikacji) i labels.json (nazwy klas)
    ├── results/                  # wykresy oceny modeli i mapy Grad-CAM z wiersza poleceń (opcjonalne)
    ├── image_prep/               # przygotowanie danych
    │   ├── sorting.py            # sortowanie plików do folderów klas
    │   └── dataset.py            # wczytanie zbioru dla classification.py i train.py
    └── tests/                    # testy pytest (API, klasyfikator, architektury, Grad-CAM)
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

Aplikacja będzie dostępna pod `http://localhost:3000`. Po klasyfikacji przy każdym zdjęciu można przełączać widok między oryginałem a mapą Grad-CAM, która pokazuje, które fragmenty obrazu najbardziej wpłynęły na wynik. Do produkcyjnego uruchomienia użyj `npm run build`, a następnie `npm run start`.

Frontend wysyła zdjęcia na adres `http://127.0.0.1:5000/`, więc backend musi działać, zanim klikniesz przesyłanie. Aby użyć innego adresu backendu, skopiuj `frontend/.env.example` do `frontend/.env.local` i zmień `NEXT_PUBLIC_API_URL` (po zmianie zrestartuj `npm run dev`). Obie części uruchamiaj w osobnych terminalach.

## API

### `POST /`

Klasyfikuje przesłane zdjęcie PCB.

- **Content-Type:** `multipart/form-data`
- **Pole formularza:** `files` (plik `.jpg`, `.jpeg` lub `.png`)

- **Parametr adresu `model`** (opcjonalny): id modelu z `GET /models`, np. `POST /?model=mobilenetv2`. Bez niego używany jest model domyślny.

Przykład:

```bash
curl -X POST "http://127.0.0.1:5000/?model=mobilenetv2" -F "files=@plytka.jpg"
```

Odpowiedź `200 OK`: prawdopodobieństwa klas zaokrąglone do dwóch miejsc po przecinku.

```json
{
  "file_name": "plytka.jpg",
  "model": "mobilenetv2",
  "mouse_bite": 0.02,
  "spur": 0.05,
  "missing_hole": 0.01,
  "short": 0.88,
  "opencircut": 0.03,
  "spurious_copper": 0.01,
  "gradcam": "data:image/jpeg;base64,/9j/4AAQ...",
  "gradcam_class": "short"
}
```

- `gradcam` to zdjęcie z nałożoną mapą Grad-CAM (JPEG jako data URL, dłuższy bok do 800 px). Można je wstawić bezpośrednio w `<img src=...>`. Mapa dotyczy klasy o najwyższym prawdopodobieństwie, której nazwa jest w `gradcam_class`.
- Obraz jest generowany w pamięci i nie jest zapisywany na dysku. Dodaj `?gradcam=0` do adresu (`POST /?gradcam=0`), aby go pominąć (odpowiedź jest wtedy mniejsza i szybsza).

| Kod | Znaczenie |
| --- | --- |
| `200` | klasyfikacja zakończona |
| `400` | brak przesłanego pliku (`{"error": "no file uploaded"}`) albo nieznany model |
| `413` | plik większy niż limit |
| `415` | nieobsługiwane rozszerzenie (dozwolone: `.jpg`, `.jpeg`, `.png`) |
| `404` | plik wybranego modelu nie istnieje na serwerze |
| `422` | plik nie jest poprawnym obrazem |
| `500` | błąd klasyfikacji |

Obraz jest przetwarzany w pamięci, bez zapisu na dysk. Klucz odpowiedzi `opencircut` (bez „i”) jest zapisany tak w kodzie, więc frontend powinien go używać w tej formie. Dodatkowo `GET /health` zwraca `{"status": "ok"}`.

### `GET /models`

Zwraca modele dostępne do wyboru (to z nich korzysta lista rozwijana w interfejsie):

```json
{
  "default": "cnn",
  "models": [
    {"id": "cnn", "name": "Custom CNN", "description": "...", "available": true},
    {"id": "mobilenetv2", "name": "MobileNetV2", "description": "...", "available": true}
  ]
}
```

`available` oznacza, że plik modelu istnieje na dysku. Każdy model jest wczytywany przy pierwszym użyciu i zostaje w pamięci, więc pierwsze zapytanie z nowym modelem trwa kilka sekund dłużej.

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

Obrazy są podawane do sieci po zmniejszeniu do 224×224 px (`config.IMG_SIZE`). Zbiór źródłowy nie jest podzielony na kategorie. Pliki trzeba wrzucić do `backend/data/train_to_sort`, `val_to_sort` i `test_to_sort`, a następnie uruchomić skrypt, który przeniesie je do folderów klas na podstawie nazw plików:

```bash
cd backend/image_prep
python sorting.py
```

## Modele

W `backend/models/` leżą:

| Plik | Opis |
| --- | --- |
| `model.h5` | własna sieć CNN (4 bloki Conv-BatchNorm-ReLU, `GlobalAveragePooling`, wejście 224×224), model domyślny |
| `model_MobileNetV2.h5` | MobileNetV2 (transfer learning) |
| `models.json` | lista modeli widocznych w aplikacji (patrz niżej) |
| `labels.json` | nazwy klas w kolejności wyjść modelu (wspólne dla wszystkich modeli) |

W interfejsie nad przyciskiem „Submit" jest lista rozwijana, w której wybierasz model. Wynik pokazuje, którym modelem został policzony. Lista pochodzi z `models/models.json`. Aby dodać własny model, skopiuj plik `.h5` do `backend/models/` i dopisz wpis:

```json
{ "id": "moj_model", "name": "Mój model", "file": "moj_model.h5", "description": "Krótki opis." }
```

Pierwszy wpis jest modelem domyślnym (zmienisz to zmienną środowiskową `PCB_DEFAULT_MODEL=<id>`). Model musi mieć 6 wyjść zgodnych z `labels.json` i przyjmować wejście 224×224 w skali 0-255 (normalizacja ma być warstwą wewnątrz modelu, tak jak w modelach z `classification.py`). Plik musi leżeć w `backend/models/`, a nowy wpis zadziała po restarcie serwera.

Augmentacja (odbicia, obrót, powiększenie) i normalizacja (`Rescaling`) są warstwami wewnątrz modeli. Dzięki temu serwer podaje surowe piksele 0-255, a model sam je skaluje. Augmentacja działa tylko w trenowaniu.

Obraz jest zmniejszany w serwerze tak samo jak podczas treningu (`tf.image.resize`, interpolacja dwuliniowa, patrz `classifier.PCBClassifier.preprocess`). Pilnuje tego test `test_preprocess_consistency.py`. Jeśli zmienisz sposób skalowania w jednym miejscu, zmień go też w drugim, bo inaczej model zobaczy w aplikacji inne obrazy niż podczas nauki.

Wyniki treningu (`model_trained.h5`, `model_cnn.h5`) są w `.gitignore`. Aby wystawić taki model w aplikacji, sprawdź go najpierw przez `check_prediction.py`, a potem dopisz do `models/models.json` (możesz też skopiować go na `models/model.h5`, żeby zastąpić model domyślny).

## Trenowanie i ocena modelu

Wszystkie polecenia uruchamiaj z katalogu `backend`, ponieważ ścieżki do modeli i danych są względne. Do trenowania zainstaluj `pip install -r requirements-train.txt`.

| Cel | Polecenie | Efekt |
| --- | --- | --- |
| Trening własnej CNN od zera | `python classification.py --arch cnn --epochs 20` | zapisuje `models/model_cnn.h5` |
| Trening MobileNetV2 | `python classification.py --arch mobilenet --epochs 10` | zapisuje `models/model_MobileNetV2.h5` (baza zamrożona) |
| Fine-tuning MobileNetV2 | `python classification.py --arch mobilenet --unfreeze --lr 1e-5` | trenuje też bazę z małym learning rate |
| Douczanie istniejącego modelu | `python train.py --model models/model.h5` | zapisuje `models/model_trained.h5` |
| Ocena modelu | `python check_prediction.py` | trafność, macierz pomyłek, wykresy w `results/evaluation/` |
| Porównanie dwóch modeli | `python check_prediction.py --compare-model models/model_MobileNetV2.h5` | dodatkowy wykres porównawczy |

Skrypty trenujące:
- biorą dane z `data/training/`, a walidację z `data/validation/` (jeśli ten folder istnieje; zmienisz to przez `--val-dir`). Osobny folder walidacji jest zalecany, bo kafelki z tej samej płytki nie trafiają wtedy jednocześnie do treningu i walidacji. Bez niego `data/training/` jest dzielone losowo 80/20, co zawyża wynik walidacji,
- nigdy nie nadpisują `models/model.h5` (wynik trafia do osobnego pliku, `--output` zmienia nazwę),
- kończą trening, gdy `val_loss` nie poprawia się przez 5 epok, i zapisują najlepszą wersję,
- parametry: `--epochs`, `--batch-size`, `--lr`.

`check_prediction.py` czyta zbiór testowy z `data/testing/` (zmiana przez pierwszy argument) i bierze nazwy klas z `labels.json`. Opcja `--no-show` zapisuje wykresy bez wyświetlania okien. Kolejność klas w `labels.json` musi odpowiadać kolejności wyjść modelu, czyli alfabetycznej kolejności folderów klas.

## Grad-CAM

Grad-CAM pokazuje, które fragmenty obrazu najbardziej wpłynęły na decyzję modelu. W aplikacji backend dołącza mapę do każdej odpowiedzi (pole `gradcam`, patrz [API](#api)), a frontend wyświetla ją przełącznikiem „Original / Grad-CAM". Nic nie jest zapisywane na dysku.

Mapy można też wygenerować z wiersza poleceń (działa dla własnej CNN i dla MobileNetV2):

```bash
python gradcam.py sciezka/do/zdjecia.jpg [--model models/model.h5] [--class-idx 3]
```

Wynik trafia wtedy do `results/gradcam/`. Bez `--class-idx` mapa dotyczy klasy przewidzianej przez model, a z nim klasy, którą wskażesz.

Obliczenia nie wymagają matplotlib (paleta kolorów jest zaimplementowana w NumPy), więc serwer ma tylko zależności z `requirements.txt`.

## Trenowanie na GPU

TensorFlow 2.11 i nowsze nie obsługują GPU w natywnym Windows. Skrypty `classification.py` i `train.py` same wykrywają GPU i wypisują, czy je używają, ale kartę NVIDIA da się wykorzystać tylko na:
- **WSL2 (Ubuntu na Windows)** ze sterownikiem NVIDIA dla Windows: w środowisku Pythona zainstaluj `pip install tensorflow[and-cuda]==2.20.0`,
- Linuksie lub w Google Colab z GPU.

Sprawdzenie: `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"` nie może zwrócić pustej listy. Klasyfikacja pojedynczego zdjęcia w aplikacji działa wystarczająco szybko na CPU.

## Testy

```bash
cd backend
pip install -r requirements-dev.txt
pytest tests
```

Testy sprawdzają walidację żądań (`400`, `415`, `422`), format odpowiedzi (w tym pole `gradcam`), klasyfikator (w tym identyczność przetwarzania obrazu w serwerze i w treningu), budowę architektur oraz Grad-CAM. Test z prawdziwym modelem uruchamia się, gdy `models/model.h5` istnieje. Te same testy działają w GitHub Actions przy każdym pushu.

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

## Ograniczenia

- Liczby jakości modeli zmierz własnoręcznie na zbiorze testowym poleceniem `python check_prediction.py` i traktuj tylko takie wyniki jako wiarygodne.
- Modele rozróżniają tylko 6 typów defektów. Nie ma klasy „płytka bez defektu”, więc dla poprawnej płytki wynik też wskaże jakąś klasę (najbardziej prawdopodobną). Interfejs pokazuje ją jako „Most likely”, a nie jako potwierdzony defekt.
- Model klasyfikuje cały obraz do jednej klasy. Nie wskazuje położenia defektu (do tego służy Grad-CAM jako wskazówka, ale to nie jest detekcja). Obrazy z kilkoma różnymi defektami mogą być klasyfikowane niejednoznacznie.
- Zbiór pochodzi z jednej serii płytek i warunków oświetlenia, więc wynik na zdjęciach z innego źródła może być gorszy.
- Modele `.h5` są w repozytorium jako zwykłe pliki, co powiększa historię gita. Przy dalszym rozwoju warto użyć Git LFS albo GitHub Releases.
