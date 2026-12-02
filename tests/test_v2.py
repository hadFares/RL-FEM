"""Vérifications des options de la v2 : Err relatif, avantages normalisés par assemblage,
configuration choisie par NUIT_CONFIG, grandeurs de la résolution tout U.

Lancer avec : uv run pytest tests/test_v2.py
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import env  # noqa: E402
import ppo  # noqa: E402
from generator import generate_assembly  # noqa: E402
from graph import u_features  # noqa: E402
from mesh import level_sizes  # noqa: E402


def test_err_relatif():
    cfg = {"recompense": {"alpha": 1.0, "beta": 30.0, "gamma": 2.0, "err_relatif": True}}
    r = env.combine(0.01, 0.5, 0.1, cfg, dT_f=25.0)
    assert r == pytest.approx(-(0.01 + 30.0 * 0.5 / 25.0 + 2.0 * 0.1))
    with pytest.raises(ValueError):
        env.combine(0.01, 0.5, 0.1, cfg)
    cfg_k = {"recompense": {"alpha": 1.0, "beta": 0.1, "gamma": 2.0}}   # nuit 1 : dT_f ignoré
    assert env.combine(0.01, 0.5, 0.1, cfg_k, dT_f=25.0) == pytest.approx(-(0.01 + 0.05 + 0.2))


def test_avantages_groupe():
    R = torch.tensor([[0.0, 1.0, 2.0, 3.0], [0.0, 0.001, 0.002, 0.003]])
    A = ppo.advantages(R, norm="groupe")
    assert torch.allclose(A[0], A[1], atol=1e-4)          # même poids pour les deux assemblages
    assert torch.allclose(A.sum(1), torch.zeros(2), atol=1e-6)
    lot = ppo.advantages(R)                                # nuit 1 : le premier domine
    assert lot[0].abs().max() > 100 * (lot[1] - lot[1].mean()).abs().max()


def test_config_par_variable(monkeypatch):
    monkeypatch.setenv("NUIT_CONFIG", "config/v2.json")
    assert env.config_path().name == "v2.json"
    monkeypatch.delenv("NUIT_CONFIG")
    assert env.config_path().name == "nuit.json"


def test_grandeurs_tout_U():
    asm = generate_assembly((3, 6), 10_000_123)
    U = u_features(asm)
    sol = env.solve_levels(asm, [len(level_sizes()) - 1] * len(asm.plates))
    rise = sol.maxima - asm.T_inf
    assert U.shape == (len(asm.plates), 2)
    assert np.allclose(U[:, 0], rise / (asm.T_crit - asm.T_inf))
    assert np.allclose(np.exp(U[:, 1]), rise)
