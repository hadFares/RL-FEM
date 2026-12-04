"""Politiques GNN à passage de messages : P = softmax par sommet des scores, de forme (L, n).

Architecture « residuelle » : Z^(0) = enc(X̃), Z^(k) = LayerNorm(Z^(k-1) + upd_k([Z^(k-1)  Ã msg_k(Z^(k-1))])),
scores = rho([Z^(K)  X̃]). La connexion résiduelle et la normalisation gardent l'information et le
gradient jusqu'aux entrées ; X̃ arrive aussi directement à la tête. K = 0 : MLP par plaque.

msg_k, upd_k, enc et rho sont des MLP appliqués ligne par ligne ; rho est commun à tous les sommets
et sort L scores (un par niveau de maillage). Rien ne dépend de la numérotation : permuter les
plaques permute les colonnes de P. Plusieurs graphes se traitent ensemble avec A diagonale par
blocs.

La standardisation de X (moyenne, écart-type) et l'échelle de A sont des tampons du module,
fixés sur le jeu d'entraînement (set_normalization) et enregistrés avec les poids ; la politique
prend donc les (A, X) bruts de graph.build_graph.
"""

import torch
from torch import nn

ARCHITECTURES = ("residuelle",)


def mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(), nn.Linear(d_hidden, d_out))


class _Policy(nn.Module):
    """Tampons de normalisation et lois de sortie."""

    architecture = ""

    def __init__(self, in_dim: int, K: int, L: int):
        super().__init__()
        self.K, self.L = K, L
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.register_buffer("a_scale", torch.tensor(1.0))

    def _near_uniform_output(self) -> None:
        with torch.no_grad():                 # politique presque uniforme au départ
            self.rho[-1].weight.mul_(0.01)
            self.rho[-1].bias.zero_()

    def set_normalization(self, x_mean, x_std, a_scale: float) -> None:
        self.x_mean.copy_(torch.as_tensor(x_mean, dtype=torch.float32))
        self.x_std.copy_(torch.as_tensor(x_std, dtype=torch.float32).clamp_min(1e-6))
        self.a_scale.fill_(float(a_scale))

    def logits(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """Scores (n, L)."""
        raise NotImplementedError

    def log_probs(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """log P, de forme (L, n)."""
        return torch.log_softmax(self.logits(A, X), dim=1).T

    def forward(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        """P, de forme (L, n) : la colonne i est la loi du niveau de la plaque i."""
        return torch.softmax(self.logits(A, X), dim=1).T


class ResGNNPolicy(_Policy):
    architecture = "residuelle"

    def __init__(self, in_dim: int, K: int, hidden: int = 64, L: int = 5):
        super().__init__(in_dim, K, L)
        self.enc = mlp(in_dim, hidden, hidden)
        self.msg = nn.ModuleList(mlp(hidden, hidden, hidden) for _ in range(K))
        self.upd = nn.ModuleList(mlp(2 * hidden, hidden, hidden) for _ in range(K))
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(K))
        self.rho = mlp(hidden + in_dim, hidden, L)
        self._near_uniform_output()

    def embeddings(self, A: torch.Tensor, X: torch.Tensor) -> list[torch.Tensor]:
        """[X̃, Z^(0), ..., Z^(K)] (pour les diagnostics couche par couche)."""
        Xs = (X - self.x_mean) / self.x_std
        A = A * self.a_scale
        Z = self.enc(Xs)
        out = [Xs, Z]
        for msg, upd, norm in zip(self.msg, self.upd, self.norm):
            Z = norm(Z + upd(torch.cat([Z, A @ msg(Z)], dim=1)))
            out.append(Z)
        return out

    def logits(self, A: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        emb = self.embeddings(A, X)
        return self.rho(torch.cat([emb[-1], emb[0]], dim=1))


def make_policy(in_dim: int, K: int, hidden: int = 64, L: int = 5, architecture: str = "residuelle") -> _Policy:
    if architecture == "residuelle":
        return ResGNNPolicy(in_dim, K, hidden, L)
    raise ValueError(f"architecture inconnue : {architecture} ({', '.join(ARCHITECTURES)})")
