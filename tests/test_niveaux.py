"""T1 : L niveaux de maillage (tailles, rang des actions en base L, sorties de la politique)."""

import math

import numpy as np
import pytest
import torch

from learning import ppo
from baselines.exhaustive import action_index, all_actions
from problem.mesh import REFERENCE_LEVEL, check_sizes, level_names, level_sizes
from learning.policy import make_policy


@pytest.mark.parametrize("L", [3, 5, 8])
def test_rang_des_actions_en_base_L(L):
    n = 3 if L == 8 else 4
    acts = all_actions(n, L)
    assert acts.shape == (L**n, n)
    assert all(action_index(a, L) == k for k, a in enumerate(acts))
    with pytest.raises(ValueError):
        action_index([L] * n, L)


def test_tailles_croissantes_et_reference_au_niveau_0():
    sizes = level_sizes()
    assert all(b > a for a, b in zip(sizes, sizes[1:]))
    assert REFERENCE_LEVEL == 0 and sizes[REFERENCE_LEVEL] == min(sizes)
    assert level_names(sizes)[-1] == "un nœud" and level_names([1.0, 2.0]) == ["1 mm", "2 mm"]
    for bad in ([2.0, 1.0], [1.0, 1.0, 4.0], [1.0], [0.0, 1.0]):
        with pytest.raises(ValueError):
            check_sizes(bad)
    assert check_sizes([1, 4, 1000]) == [1.0, 4.0, 1000.0]   # sans « un nœud » ou avec, au choix


@pytest.mark.parametrize("L", [3, 5, 8])
def test_politique_sort_L_lois_presque_uniformes(L):
    torch.manual_seed(0)
    n, d = 7, 6
    pol = make_policy(d, K=3, L=L).eval()
    A = torch.rand(n, n)
    A = (A + A.T) * (torch.rand(n, n) < 0.4)
    A.fill_diagonal_(0)
    with torch.no_grad():
        P = pol(A, torch.randn(n, d))
    assert P.shape == (L, n)
    assert torch.allclose(P.sum(0), torch.ones(n), atol=1e-6)
    assert float((P - 1 / L).abs().max()) < 0.01


def test_joint_logprob_a_5_niveaux():
    rng = np.random.default_rng(3)
    P = rng.dirichlet(np.ones(5), size=6).T                  # (5, 6), colonnes de somme 1
    levels = [4, 0, 2, 1, 3, 4]
    expected = sum(math.log(P[lv, i]) for i, lv in enumerate(levels))
    P_t = torch.tensor(P)
    assert float(ppo.joint_logprob(P_t, levels)) == pytest.approx(expected, rel=1e-12)
    logP = torch.log(P_t)
    assert float(ppo.joint_logprob_from_log(logP, torch.tensor(levels))) == pytest.approx(expected, rel=1e-12)
    many = torch.tensor([levels, [0] * 6])
    got = ppo.joint_logprob_from_log(logP, many)
    assert float(got[1]) == pytest.approx(sum(math.log(P[0, i]) for i in range(6)), rel=1e-12)
