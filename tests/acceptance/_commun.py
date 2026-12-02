"""Outils communs aux tests d'acceptation."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from config import load_config  # noqa: E402

# Graines réservées aux tests d'acceptation : disjointes des graines de la v3.
SEEDS_ACCEPTANCE = range(10_000_000, 10_001_000)


def load_cfg() -> dict:
    return load_config()
