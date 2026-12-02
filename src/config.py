"""Configuration de la v3 et empreinte des caches.

La configuration est lue dans config/v3.json, ou dans le fichier désigné par la variable
d'environnement MAILLAGE_CONFIG (chemin relatif à la racine du dépôt), héritée par les
processus de calcul.

Empreinte physique : hash court du générateur, des tailles de maille et de la version du
solveur. Tout cache (références fines, termes par action) est rangé dans un dossier qui porte
cette empreinte : une configuration ne relit jamais en silence les résultats d'une autre.
"""

import copy
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "config" / "v3.json"

# À changer dès que le maillage, le solveur ou le calcul des termes changent de sens
SOLVER_VERSION = "v3.1"   # v3.1 : maillage sans lissage final (T4)


def config_path() -> Path:
    """config/v3.json, ou le fichier désigné par MAILLAGE_CONFIG."""
    name = os.environ.get("MAILLAGE_CONFIG")
    return ROOT / name if name else DEFAULT


def load_config(path=None) -> dict:
    return json.loads(Path(path or config_path()).read_text(encoding="utf-8"))


def physics_hash(cfg: dict) -> str:
    """Empreinte (10 caractères hexadécimaux) de ce qui détermine les champs calculés."""
    key = {"generateur": cfg["generateur"], "tailles_mm": cfg["niveaux"]["tailles_mm"],
           "solveur": SOLVER_VERSION}
    return hashlib.sha1(json.dumps(key, sort_keys=True).encode()).hexdigest()[:10]


def cache_dir(cfg: dict, name: str) -> Path:
    """results/cache/v3_<empreinte>/<name>."""
    return ROOT / "results" / "cache" / f"v3_{physics_hash(cfg)}" / name


def with_n_range(cfg: dict, n_range) -> dict:
    """Copie de cfg avec une autre plage de n (validation de l'oracle à petit n)."""
    c = copy.deepcopy(cfg)
    c["generateur"]["n_range"] = list(n_range)
    return c


def results_dir(cfg: dict) -> Path:
    return ROOT / cfg.get("dossier_resultats", "results/v3")


def figures_dir(cfg: dict) -> Path:
    return ROOT / cfg.get("dossier_figures", "figures/v3")
