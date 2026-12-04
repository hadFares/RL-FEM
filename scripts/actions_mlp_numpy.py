"""Actions du MLP de Karam sur le jeu de test, sans torch (inférence numpy).

torch n'a pas de roue pour macOS x86_64 : on lit model.pt (archive zip de torch) à la main et on
refait le passage avant (standardisation -> Linear/ReLU -> Linear/ReLU -> Linear -> argmax).
Les caractéristiques viennent de src/policy_mlp.build_features (torch remplacé par un module vide).

Usage : uv run python scripts/actions_mlp_numpy.py results/v3/mlp/graine_0/model.pt results/v3/mlp/actions_test_graine_0.json
Vérifié : les parts de niveaux reproduisent exactement results/v3/mlp/evaluation.csv (graines 0 et 1).
"""
import pickle
import sys
import types
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Module torch factice, juste assez pour importer policy_mlp (définition de classe)
fake = types.ModuleType("torch")
fake.nn = types.SimpleNamespace(Module=object)
fake.Tensor = object
sys.modules["torch"] = fake
sys.modules["torch.nn"] = fake.nn

from config import load_config  # noqa: E402
from problem.generator import generate_assembly  # noqa: E402
from learning.policy_mlp import build_features  # noqa: E402

DTYPES = {"FloatStorage": np.float32, "DoubleStorage": np.float64, "LongStorage": np.int64}


def load_torch_zip(path):
    z = zipfile.ZipFile(path)
    prefix = z.namelist()[0].split("/")[0]

    def rebuild(storage, offset, size, stride, *rest):
        a = storage[offset:]
        if not size:
            return a[:1].reshape(())
        return np.lib.stride_tricks.as_strided(a, shape=size, strides=[s * a.itemsize for s in stride]).copy()

    class U(pickle.Unpickler):
        def find_class(self, mod, name):
            if name == "_rebuild_tensor_v2":
                return rebuild
            if mod == "torch" and name in DTYPES:
                return name
            if mod == "collections" and name == "OrderedDict":
                import collections
                return collections.OrderedDict
            return super().find_class(mod, name)

        def persistent_load(self, pid):
            _, stype, key, _, _ = pid
            return np.frombuffer(z.read(f"{prefix}/data/{key}"), dtype=DTYPES[stype])

    return U(z.open(f"{prefix}/data.pkl")).load()


def main(model_path, out_path):
    m = load_torch_zip(model_path)
    sd = m["state_dict"]
    cfg = load_config()
    lo, hi = cfg["graines"]["test"]
    actions = {}
    for seed in range(lo, hi):
        assembly = generate_assembly(seed, cfg["generateur"])
        _, X = build_features(assembly, voisinage=m["voisinage"])
        h = (X - sd["x_mean"]) / sd["x_std"]
        h = np.maximum(h @ sd["net.0.weight"].T + sd["net.0.bias"], 0)
        h = np.maximum(h @ sd["net.2.weight"].T + sd["net.2.bias"], 0)
        logits = h @ sd["net.4.weight"].T + sd["net.4.bias"]
        actions[str(seed)] = [int(v) for v in logits.argmax(axis=1)]
    Path(out_path).write_text(__import__("json").dumps(actions))
    print(len(actions), "actions écrites ; niveaux :", np.bincount(np.concatenate(list(actions.values())), minlength=5))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
