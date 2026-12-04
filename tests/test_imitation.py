"""T9 complète : coûts par plaque au point final d'une descente, pertes de l'imitation."""

from types import SimpleNamespace

import numpy as np
import torch

from learning.imitation_complete import loss_fn, one_step_targets
from baselines.oracle import plate_costs, run_oracle


class FakeEvaluator:
    """Même interface qu'oracle.Evaluator, avec une récompense synthétique r(action)."""

    def __init__(self, n, L, f):
        self.L, self.f = L, f
        self.asm = {"a": SimpleNamespace(plates=[None] * n)}

    def ensure(self, pairs):
        return len(list(pairs))

    def rewards(self, k, actions, rc):
        return np.array([self.f(tuple(a)) for a in actions])

    def save(self):
        pass


def test_couts_par_plaque_recompense_separable():
    target, w = (3, 0, 4, 1), (1.0, 0.5, 2.0, 0.1)
    f = lambda a: -sum(wi * (x - t) ** 2 for wi, x, t in zip(w, a, target))  # noqa: E731
    ev = FakeEvaluator(4, 5, f)
    a = run_oracle(ev, ["a"], {"g": None}, uniform_starts=[1])[("a", "g")]["action"]
    assert a == target
    C = plate_costs(ev, "a", a, None)
    expected = np.array([[wi * (lv - t) ** 2 for wi, t in zip(w, target)] for lv in range(5)])
    assert C.shape == (5, 4) and np.allclose(C, expected)


def test_professeur_un_pas_recompense_separable():
    """Récompense séparable : les meilleurs changements depuis la base, appliqués ensemble, donnent
    l'optimum, et les coûts décalés valent w_i (l - t_i)^2."""
    target, w = (3, 0, 4, 1), (1.0, 0.5, 2.0, 0.1)
    f = lambda a: -sum(wi * (x - t) ** 2 for wi, x, t in zip(w, a, target))  # noqa: E731
    ev = FakeEvaluator(4, 5, f)
    rec = one_step_targets(ev, ["a"], [ev.asm["a"]], 1, None)[0]
    assert tuple(rec["action"]) == target
    assert rec["r"] == 0.0 and rec["r_meilleur_uniforme"] == f((1, 1, 1, 1))
    expected = np.array([[wi * (lv - t) ** 2 for wi, t in zip(w, target)] for lv in range(5)])
    assert np.allclose(rec["couts"], expected)
    assert rec["resolutions"] == 4 * 4 + 2


def test_couts_positifs_au_point_final():
    """Récompense quelconque : au point final d'une descente, aucun changement d'une plaque n'améliore."""
    rng = np.random.default_rng(1)
    table = {}
    f = lambda a: table.setdefault(a, float(rng.normal()))  # noqa: E731
    ev = FakeEvaluator(5, 3, f)
    action = run_oracle(ev, ["a"], {"g": None}, uniform_starts=[0])[("a", "g")]["action"]
    C = plate_costs(ev, "a", action, None)
    assert C.min() >= -1e-12
    assert np.all(C[list(action), np.arange(5)] == 0)


class FixedPolicy:
    def __init__(self, logits):
        self.logits = logits                      # (n, L)

    def log_probs(self, A, X):
        return torch.log_softmax(self.logits, dim=1).T


def test_pertes():
    logits = torch.tensor([[2.0, 0.0, -1.0], [0.0, 1.0, 0.0]])        # 2 plaques, L = 3
    C = torch.tensor([[0.0, 0.5], [0.3, 0.0], [1.0, 0.2]])            # (L, n), cible (0, 1)
    graphs = {0: (torch.zeros(2, 2), torch.zeros(2, 1))}
    targets = {0: (torch.tensor([0, 1]), C)}
    pol = FixedPolicy(logits)
    logP = torch.log_softmax(logits, dim=1).T
    dure = loss_fn(pol, graphs, targets, [0], "dure")
    assert torch.isclose(dure, -(logP[0, 0] + logP[1, 1]) / 2)
    assert torch.isclose(loss_fn(pol, graphs, targets, [0], "douce:1e-4"), dure)      # T -> 0 : perte dure
    assert torch.isclose(loss_fn(pol, graphs, targets, [0], "regret"), (logP.exp() * C).sum(0).mean())
    q = torch.softmax(-C / 0.3, dim=0)
    assert torch.isclose(loss_fn(pol, graphs, targets, [0], "douce:0.3"), -(q * logP).sum(0).mean())
