import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "partA"))

from src.partA.config import *
from src.partA.data_processing import is_non_empty_verse, align_verses


def test_is_non_empty_verse():
    assert not is_non_empty_verse({"text": "   "})
    assert is_non_empty_verse({"text": "word"})

def test_align_verses():
    def verse(n):
        return {"book": "book", "chapter": 1, "verse": n, "text": f"Verse {n}"}
    aligned = align_verses({"en": [verse(1), verse(2)], "fr": [verse(1), verse(3)]})
    assert [v["verse"] for v in aligned["en"]] == ["MAT 1.2"]
    assert [v["verse"] for v in aligned["fr"]] == ["MAT 1.2"]

