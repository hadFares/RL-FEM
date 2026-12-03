"""Oracle v3 : descente plaque par plaque multi-départs (docs/plan_complexification.md, §2).

Depuis une action de départ, on essaie tous les changements de niveau d'une seule plaque
(n (L - 1) voisins) et on garde le meilleur s'il améliore r ; on recommence jusqu'à ce que plus
rien n'améliore. Départs : chaque action uniforme (L départs), plus l'action de la GNN quand elle
existe. L'oracle garde la meilleure action trouvée. Il a besoin de la solution fine pour calculer
r : c'est une référence, pas une méthode utilisable en pratique.

Les termes bruts (N, Err en K, M^g) de chaque (assemblage, action) sont gardés par Evaluator, en
mémoire et sur disque (results/cache/v3_<empreinte>/termes/), et partagés entre départs, réglages
de poids et méthodes. Toutes les descentes en cours (assemblages, réglages, départs) avancent
ensemble, par tours : à chaque tour, les voisins absents du cache sont calculés en parallèle.

Une descente qui arrive sur une action déjà visitée par une autre descente du même assemblage et
du même réglage suivrait ensuite exactement le même chemin (la descente est déterministe) : on
l'arrête, et son point final est celui de l'autre. Cela ne change pas le résultat de l'oracle.
"""

import os
import pickle
import time
from pathlib import Path

import numpy as np

import env
from config import cache_dir
from mesh import level_sizes

CHUNK = 24        # actions par tâche envoyée aux processus de calcul
TOL = 1e-12       # amélioration minimale de r pour faire un pas
SAVE_EVERY_S = 300  # écriture du cache disque au plus toutes les 5 minutes (et à la fin de l'oracle)

# Grille de poids de la calibration (T7, étape 2)
WEIGHT_GRID = [(beta, gamma) for beta in (10.0, 30.0, 100.0) for gamma in (2.0, 10.0, 30.0)]


def weight_name(beta: float, gamma: float) -> str:
    return f"b{beta:g}_g{gamma:g}"


def weight_settings(rc: dict, grid=WEIGHT_GRID) -> dict:
    """{nom: section "recompense" avec ces (beta, gamma)} ; le reste de rc est inchangé."""
    return {weight_name(b, g): {**rc, "beta": b, "gamma": g} for b, g in grid}


class Evaluator:
    """Termes bruts par (assemblage, action), calculés en parallèle et gardés en cache.

    Un assemblage est désigné par une clé « graine_empreinte » (l'empreinte porte sur son
    contenu et sur les tailles de maille). persist : cache aussi écrit sur disque, un fichier
    par assemblage, fusionné avec ce qui s'y trouve déjà.
    """

    def __init__(self, cfg: dict, pool=None, persist: bool = True):
        self.cfg, self.pool, self.persist = cfg, pool, persist
        self.sizes = level_sizes(cfg)
        self.L = len(self.sizes)
        self.dir = cache_dir(cfg, "termes")
        self.asm, self.info, self.terms = {}, {}, {}
        self._dirty: set[str] = set()
        self._last_save = time.time()
        self.computed = 0

    def key(self, assembly) -> str:
        return f"{assembly.seed}_{env._fingerprint(assembly, self.sizes)}"

    def _map(self, f, tasks):
        return self.pool.map(f, tasks, chunksize=1) if self.pool is not None else [f(t) for t in tasks]

    def add(self, assemblies) -> list[str]:
        """Enregistre des assemblages (références calculées au besoin) ; renvoie leurs clés."""
        keys, new = [], []
        for a in assemblies:
            k = self.key(a)
            keys.append(k)
            if k not in self.asm:
                self.asm[k] = a
                self.terms[k] = self._load(k)
                new.append(a)
        for a, inf in zip(new, self._map(env.info_task, [(a, self.cfg) for a in new])):
            self.info[self.key(a)] = inf
        return keys

    def ensure(self, pairs) -> int:
        """Calcule les termes des (clé, action) absents du cache. Renvoie le nombre de résolutions."""
        todo: dict[str, set] = {}
        for k, a in pairs:
            a = tuple(int(v) for v in a)
            if a not in self.terms[k]:
                todo.setdefault(k, set()).add(a)
        tasks = [(k, acts[s:s + CHUNK]) for k, acts in ((k, sorted(v)) for k, v in todo.items())
                 for s in range(0, len(acts), CHUNK)]
        args = [(self.asm[k], acts, self.cfg) for k, acts in tasks]
        results = (self.pool.imap(env.raw_terms_task, args, chunksize=1) if self.pool is not None
                   else map(env.raw_terms_task, args))
        n = 0
        for (k, acts), res in zip(tasks, results):
            for a, (N, err_K, Mg) in zip(acts, res):
                self.terms[k][a] = (int(N), float(err_K), np.asarray(Mg, dtype=float))
            n += len(acts)
            self._dirty.add(k)
        self.computed += n
        if self.persist and time.time() - self._last_save > SAVE_EVERY_S:
            self.save()
        return n

    def details(self, k: str, actions, rc: dict) -> dict:
        """Tps, Err (relatif et en K), Seuil, r, N et M^g de chaque action (déjà calculée)."""
        rows = [self.terms[k][tuple(int(v) for v in a)] for a in actions]
        N = np.array([r[0] for r in rows], dtype=float)
        err_K = np.array([r[1] for r in rows])
        Mg = np.stack([r[2] for r in rows]) if rows else np.zeros((0, len(self.info[k].Mf)))
        tps, err, seuil = env.reward_terms(N, err_K, Mg, self.info[k], rc)
        return {"tps": tps, "err": err, "err_K": err_K, "seuil": seuil, "r": env.combine(tps, err, seuil, rc),
                "N": N, "Mg": Mg}

    def rewards(self, k: str, actions, rc: dict) -> np.ndarray:
        return self.details(k, actions, rc)["r"]

    def _path(self, k: str) -> Path:
        return self.dir / f"{k}.pkl"

    def _load(self, k: str) -> dict:
        if self.persist and self._path(k).exists():
            return pickle.loads(self._path(k).read_bytes())
        return {}

    def save(self) -> None:
        """Écrit les caches modifiés, fusionnés avec ce qu'un autre processus a pu écrire."""
        self._last_save = time.time()
        if not self.persist or not self._dirty:
            return
        self.dir.mkdir(parents=True, exist_ok=True)
        for k in self._dirty:
            merged = self._load(k)
            merged.update(self.terms[k])
            self.terms[k] = merged
            tmp = self._path(k).with_suffix(f".{os.getpid()}.tmp")
            tmp.write_bytes(pickle.dumps(merged, protocol=pickle.HIGHEST_PROTOCOL))
            os.replace(tmp, self._path(k))
        self._dirty.clear()


def neighbors(action: tuple, L: int) -> list[tuple]:
    """Les n (L - 1) actions qui diffèrent de `action` par le niveau d'une seule plaque."""
    return [action[:i] + (other,) + action[i + 1:] for i, lv in enumerate(action) for other in range(L) if other != lv]


def plate_costs(ev: Evaluator, k: str, action, rc: dict) -> np.ndarray:
    """Coût de chaque niveau pour chaque plaque, les autres plaques gardant leur niveau :
    C[l, i] = r(action) - r(action avec la plaque i au niveau l), de forme (L, n), nul au niveau
    de `action`. Au point final d'une descente, ces voisins sont déjà dans le cache et C >= 0."""
    action = tuple(int(v) for v in action)
    nbs = neighbors(action, ev.L)
    ev.ensure((k, a) for a in nbs)
    r0 = ev.rewards(k, [action], rc)[0]
    C = np.zeros((ev.L, len(action)))
    for a, r in zip(nbs, ev.rewards(k, nbs, rc)):
        i = next(j for j, (x, y) in enumerate(zip(a, action)) if x != y)
        C[a[i], i] = r0 - r
    return C


def run_oracle(ev: Evaluator, keys, settings: dict, extra_starts: dict | None = None, log=None,
               uniform_starts=None) -> dict:
    """Oracle multi-départs pour chaque assemblage (clé) et chaque réglage de poids.

    settings       : {nom: section "recompense"} ;
    extra_starts   : {clé: [actions]} ajoutées aux départs uniformes (action de la GNN) ;
    uniform_starts : niveaux des départs uniformes (par défaut les L niveaux : l'oracle du plan).
    Renvoie {(clé, nom): {"action", "r", "depart", "finals", "pas", "resolutions"}} où
    "resolutions" est le nombre d'actions distinctes dont ce (clé, nom) a eu besoin.
    """
    L = ev.L
    descents = []
    for k in keys:
        n = len(ev.asm[k].plates)
        starts = [tuple([lv] * n) for lv in (range(L) if uniform_starts is None else uniform_starts)]
        for a in (extra_starts or {}).get(k, []):
            if tuple(int(v) for v in a) not in starts:
                starts.append(tuple(int(v) for v in a))
        for name in settings:
            descents += [{"cle": k, "nom": name, "depart": s, "action": s, "pas": 0, "fini": False, "rejoint": None}
                         for s in starts]
    ev.ensure((d["cle"], d["action"]) for d in descents)
    visited, seen = {}, {}
    for i, d in enumerate(descents):
        d["r"] = float(ev.rewards(d["cle"], [d["action"]], settings[d["nom"]])[0])
        vis = visited.setdefault((d["cle"], d["nom"]), {})
        seen.setdefault((d["cle"], d["nom"]), set()).add(d["action"])
        if d["action"] in vis:                    # même départ (action de la GNN uniforme)
            d["fini"], d["rejoint"] = True, vis[d["action"]]
        else:
            vis[d["action"]] = i

    tour = 0
    while True:
        active = [i for i, d in enumerate(descents) if not d["fini"]]
        if not active:
            break
        tour += 1
        nbs = {i: neighbors(descents[i]["action"], L) for i in active}
        new = ev.ensure((descents[i]["cle"], a) for i in active for a in nbs[i])
        for i in active:
            d = descents[i]
            r = ev.rewards(d["cle"], nbs[i], settings[d["nom"]])
            seen[(d["cle"], d["nom"])].update(nbs[i])
            b = int(np.argmax(r))
            if r[b] > d["r"] + TOL:
                d["action"], d["r"], d["pas"] = nbs[i][b], float(r[b]), d["pas"] + 1
                vis = visited[(d["cle"], d["nom"])]
                if d["action"] in vis:
                    d["fini"], d["rejoint"] = True, vis[d["action"]]
                else:
                    vis[d["action"]] = i
            else:
                d["fini"] = True
        if log:
            log(f"oracle, tour {tour} : {len(active)} descentes actives, {new} résolutions nouvelles")

    def final(i):
        while descents[i]["rejoint"] is not None:
            i = descents[i]["rejoint"]
        return descents[i]

    out = {}
    for i, d in enumerate(descents):
        f = final(i)
        res = out.setdefault((d["cle"], d["nom"]), {"finals": {}, "pas": [], "action": None, "r": -np.inf})
        res["finals"][d["depart"]] = f["action"]
        res["pas"].append(d["pas"])
        if f["r"] > res["r"] + TOL or res["action"] is None:
            res.update(action=f["action"], r=f["r"], depart=d["depart"])
    for (k, name), res in out.items():
        res["resolutions"] = len(seen[(k, name)])
    ev.save()
    return out
