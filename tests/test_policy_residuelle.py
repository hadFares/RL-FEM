"""Politique GNN résiduelle (équivariance, lois, gradient jusqu'aux entrées)."""

import pytest
import torch

from learning.policy import make_policy

N, D, L = 12, 24, 5


def random_graph(seed):
    g = torch.Generator().manual_seed(seed)
    A = torch.rand(N, N, generator=g) * (torch.rand(N, N, generator=g) < 0.3)
    A = torch.triu(A, 1)
    A = A + A.T
    for i in range(N - 1):                    # une chaîne : graphe connexe
        A[i, i + 1] = A[i + 1, i] = max(float(A[i, i + 1]), 0.5)
    return A, torch.randn(N, D, generator=g)


@pytest.mark.parametrize("K", [0, 3])
def test_equivariance_et_lois(K):
    torch.manual_seed(0)
    pol = make_policy(D, K, L=L, architecture="residuelle").eval()
    A, X = random_graph(1)
    perm = torch.randperm(N)
    with torch.no_grad():
        P = pol(A, X)
        P_perm = pol(A[perm][:, perm], X[perm])
    assert P.shape == (L, N)
    assert torch.allclose(P.sum(0), torch.ones(N), atol=1e-6)
    assert torch.allclose(P_perm, P[:, perm], atol=1e-6)
    assert float((P - 1 / L).abs().max()) < 0.01            # presque uniforme au départ


def first_layer_ratio(pol):
    """Norme du gradient de la première couche / celle de la tête, pour une perte d'imitation."""
    pol.zero_grad()
    for seed in range(8):
        A, X = random_graph(seed)
        y = torch.randint(0, L, (N,), generator=torch.Generator().manual_seed(100 + seed))
        (-pol.log_probs(A, X).gather(0, y[None, :]).mean()).backward()
    first = pol.enc
    norm = lambda m: float(sum(p.grad.norm() ** 2 for p in m.parameters()) ** 0.5)  # noqa: E731
    return norm(first) / norm(pol.rho)


def test_le_gradient_atteint_les_entrees():
    """La première couche reçoit une part non négligeable du gradient de la tête."""
    torch.manual_seed(0)
    assert first_layer_ratio(make_policy(D, 3, L=L, architecture="residuelle")) > 1e-3


def test_architecture_inconnue():
    with pytest.raises(ValueError):
        make_policy(D, 3, architecture="profonde")
