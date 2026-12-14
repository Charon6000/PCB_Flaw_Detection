"""Sortuje obrazy z folderów *_to_sort do folderów klas (na podstawie nazwy pliku lub folderu).

Uruchom:  python image_prep/sorting.py   (z katalogu backend; działa też z innych miejsc)
Pliki są PRZENOSZONE. Szukamy też w podfolderach (np. train_to_sort/images/...).
"""
import shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

SPLITS = [  # (folder z nieposortowanymi plikami, folder docelowy)
    (DATA / "train_to_sort", DATA / "training"),
    (DATA / "val_to_sort", DATA / "validation"),
    (DATA / "test_to_sort", DATA / "testing"),
]

# "spurious_copper" musi być przed "spur", bo "spur" zawiera się w "spurious".
CATEGORIES = ["0_mouse_bite", "5_spurious_copper", "1_spur", "2_missing_hole", "3_short", "4_open_circuit"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def find_category(path: Path, root: Path):
    """Szuka nazwy klasy w nazwie pliku, a potem w nazwach folderów nad nim."""
    parts = [path.name] + [p.name for p in path.relative_to(root).parents][:-1]
    for text in parts:
        text = text.lower().replace("-", "_").replace(" ", "_")
        for cat in CATEGORIES:
            if cat[2:] in text:
                return cat
    return None


def sort_split(src_root: Path, dst_root: Path):
    if not src_root.exists():
        print(f"[POMINIĘTO] brak folderu: {src_root}")
        return
    files = [p for p in src_root.rglob("*") if p.is_file()]
    images = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
    print(f"\n{src_root.name}: {len(files)} plików, w tym {len(images)} obrazów")
    moved, unmatched = 0, []
    for img in images:
        cat = find_category(img, src_root)
        if cat is None:
            unmatched.append(img)
            continue
        dst = dst_root / cat
        dst.mkdir(parents=True, exist_ok=True)
        target = dst / img.name
        if target.exists():
            print(f"  [UWAGA] {target} już istnieje, pomijam {img}")
            continue
        shutil.move(str(img), str(target))
        moved += 1
    print(f"  przeniesiono: {moved}, bez dopasowanej klasy: {len(unmatched)}")
    for p in unmatched[:5]:
        print(f"    np. {p.relative_to(src_root)}")
    if not images and files:
        print("  Brak obrazów (.jpg/.png). Przykładowe pliki:",
              [p.name for p in files[:5]])


if __name__ == "__main__":
    print(f"Folder danych: {DATA}")
    for src, dst in SPLITS:
        sort_split(src, dst)