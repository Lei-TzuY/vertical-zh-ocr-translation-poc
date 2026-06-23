"""Load manually corrected OCR gold references by source filename."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


ROOT = Path(__file__).resolve().parent.parent
REFERENCES_DIR = ROOT / "references"
LEGACY_GOLD_DIR = ROOT / "gold_references"


@dataclass(frozen=True)
class GoldReference:
    """A manually corrected source text for one input image."""

    source_name: str
    path: Path
    text: str


def _key(name: str) -> str:
    return Path(name).name.casefold()


def _index(gold_dir: Path = REFERENCES_DIR) -> Dict[str, Path]:
    refs: Dict[str, Path] = {}
    for directory in (LEGACY_GOLD_DIR, gold_dir):
        if not directory.exists():
            continue
        for path in directory.glob("*.txt"):
            source_name = path.name[:-4]  # strip final ".txt"
            refs[_key(source_name)] = path
    return refs


def load_gold_reference(
    source_name: str, gold_dir: Path = REFERENCES_DIR
) -> Optional[GoldReference]:
    """Return the gold reference matching an image filename, if present."""
    path = _index(gold_dir).get(_key(source_name))
    if path is None:
        return None
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    return GoldReference(source_name=Path(source_name).name, path=path, text=text)


def split_gold_reference(text: str) -> List[str]:
    """Split a gold reference into auditable translation units."""
    return [line.strip() for line in text.splitlines() if line.strip()]
