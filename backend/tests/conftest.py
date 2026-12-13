import os
import sys
from pathlib import Path

# Testy nie ładują modelu (jest duży); testy z modelem używają fixture'a w test_classifier.py.
os.environ.setdefault("PCB_PRELOAD_MODEL", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
