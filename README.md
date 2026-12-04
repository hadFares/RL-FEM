# RL-FEM: Learning Where to Refine a Thermal Finite-Element Model

**A reinforcement-learning policy that chooses the mesh of each part of an assembly before a
thermal FEM solve: much cheaper than a uniform fine mesh, with the same pass/fail verdict on every
component.**

Course project for IFT 6162, Université de Montréal / Mila (Fall 2026).
Fares Haddar · Karamba Touré · Sofiane Moumni

## Overview

**Industrial context.** In thermal simulation, the CAD model of an assembly is not solved as is.
It is first *idealized*: for each part, an analyst decides how much detail to keep (fine mesh,
coarse mesh, shell, a single lumped node, ...). Too coarse and the result is wrong; too fine and
the solve is slow. This step is largely manual, relies on expert judgement, and is repeated for
every design variant. A good idealization keeps detail only where it changes the engineering
decision, typically: *does any component exceed its critical temperature?*

**What this repository does.** It is a **proof of concept on a simplified 2D benchmark**:
assemblies of thin plates carrying heat-dissipating components, cooled by air, where the
idealization choice is reduced to one mesh size per plate. A policy trained with reinforcement
learning reads the assembly as a graph and picks all mesh sizes in one shot, **without running
any solve to decide**. The next step is to test the approach on 3D CAD assemblies with richer
idealization choices ([section 7](#7-limitations-and-next-steps)).

**Main result.** On 100 test assemblies never seen in training (10–12 plates, up to
5¹² ≈ 244 million possible mesh combinations each), the best policy:

- recovers **64% of the achievable gain** (the improvement of a near-optimal search over the best
  uniform mesh), against 37% for the best hand-written rule, and beats that rule on **86 of 100**
  assemblies;
- cuts the estimated solver cost **~20×** compared with the uniform fine mesh (×5 in wall-clock
  time, meshing included);
- **misses none of the 180 components that actually overheat**.

## 1. The benchmark problem

![A test assembly meshed at 1 mm and its temperature field](figures/v3/affiche/en/probleme_1mm.png)

**Assemblies.** Each assembly is generated from a random seed: 10 to 12 rectangular plates joined
edge to edge in a 100 × 100 mm square, each made of one of 12 materials, from plastics and bare
FR-4 (k ≈ 0.2 W/m·K) to copper (k ≈ 390 W/m·K). Each assembly carries 2 to 8 rectangular
components (2–10 mm, 0.05–3 W) on its conductive plates, each with its own critical temperature,
15 to 40 K above ambient.

**Physics.** Steady-state heat conduction in thin plates, with convection on both faces:

$$-\nabla\cdot(k\,e\,\nabla T) + 2\,h(s)\,(T - T_\infty) = q ,$$

where $k$ is the conductivity, $e$ the thickness, $h$ the heat transfer coefficient, $T_\infty$
the air temperature and $q$ the power density of the components. Plates are in perfect thermal
contact. The air flows in a random direction, and the heat transfer coefficient decays along the
flow like a laminar boundary layer, $h(s) = h_0\,(1 + s/s_0)^{-1/2}$.
Each component is a heat source $q$ distributed exactly over the triangles it overlaps: the
injected power is exact on any mesh, and a coarse mesh smears the source, which is precisely the
error to be measured.

**Discretization.** Each plate gets one of five mesh levels: **1 mm** (the reference), **2 mm**,
**4 mm**, **8 mm**, or **one node** (the coarsest mesh possible: the plate corners plus the nodes
imposed by its neighbours). Interfaces are conforming. The reference mesh has about 6,500 nodes.
Meshes are built with Gmsh; P1 finite elements are assembled with scikit-fem and solved with a
sparse direct solver. The energy balance is checked to machine precision in the tests.

## 2. The reward

Each mesh choice $a$ (one level per plate) is meshed, solved once, compared with the 1 mm
reference, and scored as follows ($f$ refers to the reference, $g$ to the chosen mesh):

$$r(a) = -\big(\text{Cost}(a) + \beta\,\text{Err}(a) + \gamma\,\text{Thresh}(a)\big), \qquad \beta = 10,\ \gamma = 30 .$$

- **Cost** $= (N/N_f)^{3/2}$, where $N$ is the number of nodes of the chosen mesh and $N_f$ that
  of the reference: the usual scaling of a sparse direct factorization in 2D. It equals 1 for the
  reference. It is a fixed proxy rather than wall-clock time, so that the reward is not noisy.
- **Err** is the fidelity of the whole temperature field: the gap $\lvert T_f - T_g \rvert$
  between the reference and the chosen mesh, averaged over the reference nodes of each plate, then
  over plates, and divided by the maximum temperature rise.
- **Thresh** is the fidelity of the **engineering verdict**. Each component $j$ gets a smooth
  "danger level" $S_j(T) = \sigma\big((T - T_{\text{crit},j} + 5\,\text{K}) / 2\,\text{K}\big)$,
  evaluated at its maximum temperature $M_j$, and, over the $m$ components,
  $\text{Thresh} = \frac{1}{m}\sum_j \lvert S_j(M^g_j) - S_j(M^f_j) \rvert$. It is large when the
  chosen mesh and the reference disagree on whether a component is close to or above its critical
  temperature.

Each term has a role. Without Cost, the fine mesh would always be optimal. Thresh is zero far from
the critical temperatures, so Err keeps a learning signal everywhere, while Thresh concentrates
the penalty where the decision is at stake. The all-fine reference scores exactly $r = -1$. The
weights were set on separate calibration assemblies by a rule fixed in advance: the threshold term
must carry at least a third of the achievable gain, and the best choices found must use every
mesh level. Raw solver outputs are cached, so the reward can be recomputed for any weights
without solving again.

## 3. Reinforcement-learning formulation

- **One decision per assembly** (a contextual bandit). The policy sees the assembly and outputs
  all mesh levels at once; a single FEM solve then gives the reward. In deployment, the policy
  needs no solve at all to decide.
- **State: the contact graph.** Plates are nodes, described by 24 physical features (geometry,
  material and conductance, components and power density, local convection, Biot number, margin to
  the critical temperature, plus a few assembly-level quantities). Edges are weighted by contact
  length. Nothing depends on how the plates are numbered.
- **Action:** one of 5 levels per plate, drawn from a per-plate categorical distribution.
- **Training:** PPO on a fixed set of 2,000 generated assemblies. Each iteration samples 8 mesh
  choices for each of 16 assemblies, and each choice is compared with the other choices for the
  same assembly. Solves run in parallel worker processes and are cached. Everything runs on a
  CPU: PPO from scratch takes 43 minutes on a 12-core machine.
- **Why reinforcement learning.** Optimal mesh choices are expensive labels (the oracle needs about
  1,900 solves per assembly), whereas the reward of a sampled choice needs a single solve. RL
  learns directly from the solver; a cheap teacher is only used to give it a good start.
- **Data hygiene:** training, calibration (all tuning) and test (100 assemblies, seeds 600000 to
  600099) sets are disjoint. The test set was never used for any choice.

## 4. Methods compared

| Method | How it chooses the mesh | Solves per assembly |
| --- | --- | --- |
| All at 2 mm | Best uniform mesh, chosen on calibration assemblies. Defines 0% on the results scale. | 1 |
| Heuristic H1 | Hand-written rule: 2 mm on plates carrying a component, 4 mm on their neighbours, 8 mm elsewhere (tuned on calibration). | 1 |
| Planner | Greedy search without the fine solution: starts from 8 mm everywhere and refines one plate per step, choosing the step whose estimated benefit (change between successive solutions) is largest. | 20 |
| Per-plate MLP | The same small network applied to each plate separately, with 5 hand-crafted neighbourhood features; trained with PPO. | 1 |
| GNN, PPO only | Residual message-passing network (3 layers, 64 units, LayerNorm), trained with PPO from scratch. | 1 |
| **GNN, teacher + PPO** | The same network, first trained to imitate a cheap "one-step" teacher, then fine-tuned with PPO. | 1 |
| Oracle | Multi-start greedy descent, one plate at a time, using the true reward, which requires the fine solution. Defines 100%; a reference, not a usable method. | ≈ 1,900 |

- **GNN.** Each layer updates a plate's embedding from its neighbours' messages, weighted by
  contact length, with a residual connection and normalization; the output layer also sees the raw
  plate features. The policy is equivariant to plate numbering and works for any number of plates.
- **One-step teacher.** Starting from 2 mm everywhere, it gives every plate the single level change
  that improves the reward most, and applies all these changes together (about 46 solves per
  assembly, computed offline). It captures 88% of the oracle's gain on calibration assemblies,
  which makes it a cheap source of training labels.
- **Oracle.** Validated against exhaustive search on 5-plate assemblies: 99.96% of the optimal
  gain, exact optimum on 19 of 20.

## 5. Results

100 test assemblies; every method is solved on the same machine with the same code. The *share of
the gain* is 0% for 2 mm everywhere and 100% for the oracle.

![Share of the achievable gain recovered by each method on 100 unseen test assemblies](figures/v3/affiche/en/part_de_la_marge.png)

| Method | Penalty $-r$ | Share of the gain | Cost reduction vs fine mesh | Mean error | Missed overheatings (of 180) | Better than H1 (of 100) |
| --- | --- | --- | --- | --- | --- | --- |
| Oracle | 0.105 | 100% | ×21 | 0.12 K | 0 | 97 |
| **GNN, teacher + PPO** | **0.156** | **64%** | ×20 | 0.11 K | **0** | **86** |
| GNN, PPO only | 0.164 | 58% | ×25 | 0.14 K | 1 | 77 |
| Per-plate MLP | 0.177 | 49% | ×22 | 0.10 K | 1 | 77 |
| Heuristic H1 | 0.193 | 37% | ×16 | 0.11 K | 1 | — |
| All at 2 mm | 0.246 | 0% | ×7 | 0.06 K | 0 | 4 |
| Planner (20 solves) | 0.452 | −147% | ×5 (all solves) | 0.27 K | 3 | 1 |
| Fine mesh (1 mm) | 1.000 | −538% | ×1 | 0 | 0 | 2 |

**Takeaways.**

- **All learned policies beat the best hand-written rule**; the best GNN does so on 86% of the
  assemblies and never misses an overheating.
- **The graph helps.** With the same training (PPO only), the GNN reaches 58% and the per-plate
  MLP 49%. Pre-training on the teacher then lifts the GNN from 58% to 64%.
- **Searching without the reference does not pay here.** The planner's 20 solves cost more than
  its search gains, because it has to estimate the error without the fine solution.
- **Cost is a proxy.** In wall-clock time the gain is smaller: the median solve takes 0.13 s with
  the GNN's mesh and 0.69 s with the fine mesh (×5), because meshing has a fixed cost.
- **Generalization.** The per-plate MLP, trained on 10–12 plates, also works on larger
  assemblies: on 50 assemblies of 13–15 plates it scores −0.129, against −0.149 for H1 and −0.204
  for 2 mm everywhere.

**What the policy learned.**

![Mesh levels chosen by H1, the GNN and the oracle on one test assembly](figures/v3/affiche/en/exemple_maillages.png)

H1 refines every plate that carries a component. The GNN, like the oracle, keeps 2 mm where two
components sit 3–6 K away from their critical temperature (a fragile verdict) and uses a single
node where a component exceeds it by 25 K (a safe verdict). It refines **where the pass/fail
decision is at stake, not wherever there is a heat source**, which is exactly what the threshold
term rewards.

## 6. Lessons learned

- **Make the benchmark hard enough before training.** In the first two versions of the problem
  (3–6 plates, 3 mesh levels, one uniform heat source per plate), a coarse mesh everywhere was
  already close to optimal, so learning had little to add. The current version was accepted only
  after a pass criterion, measured on calibration data before any training: the oracle must
  improve on the best uniform mesh by at least 40% (65% measured), and the best simple rule must
  capture less than half of that gain (24–26% measured).
- **Check that the network can represent a known rule before running RL.** A first GNN (11 tanh
  layers, no residual connections) never learned: its layers saturated, gradients vanished, and
  PPO converged to "4 mm everywhere", worse than the best uniform mesh (a share of the gain of
  −86%). It could not even imitate rule H1 (40% of plates right). A 3-layer residual network with
  LayerNorm imitates H1 perfectly and, with the *same* PPO settings, learns from scratch.
- **A cheap teacher is a good starting point for RL.** Imitating the one-step teacher alone
  reaches the level of the hand-written rules; PPO fine-tuning then adds a statistically clear
  gain (+0.030 in reward, z = 3.6).
- **An oracle is an estimate, not a bound.** Re-solving the oracle's choices on another machine
  changes its reward by about 0.006 (small differences in Gmsh meshes matter when a component sits
  right at its threshold), which shifts every share of the gain by about 3 points. All final
  numbers are therefore measured on a single machine; the separate GNN evaluation in
  [docs/rapport_reparation.md](docs/rapport_reparation.md) gives 61% and 54% for the two GNNs.

## 7. Limitations and next steps

**Limitations.**

- One training seed per network and 100 test assemblies: the gaps between the two GNNs and the
  MLP are of the order of the standard error (the best GNN beats the MLP on 73 of 100 assemblies,
  but the mean gap is 1.4 standard errors).
- 2D geometry and linear steady-state physics (conduction and convection).
- The only idealization choice is the mesh size of each plate.

**Next steps.**

- **3D assemblies from CAD**, where a solve takes minutes to hours and a policy that decides
  without solving is most valuable.
- **Richer idealization actions**: defeaturing, solid-to-shell conversion, lumping several parts
  into one node, equivalent contact conductances.
- **Richer physics**: radiation, transient loads, contact resistances, several load cases.
- **Larger assemblies** (hundreds of parts), where the graph formulation scales naturally.
- More seeds, longer training, and sequential decisions with intermediate solves.

## 8. Getting started

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). A CPU is enough.

```bash
git clone https://github.com/hadFares/RL-FEM.git
cd RL-FEM
uv sync                                  # creates .venv with PyTorch, scikit-fem, Gmsh, ...
uv run pytest -q                         # 77 tests, about 1 minute
uv run python plots/v3_exemple.py 1      # figures/v3/exemple_assemblage.png, a few seconds
```

On minimal Linux images, the Gmsh wheel needs a few system libraries (for example `libglu1-mesa`,
`libxrender1`, `libxcursor1`, `libxft2`, `libxinerama1`).

**Reproducing the experiments.** Command-line options are in French (`--dossier`: output folder,
`--graine`: seed, `--processus`: worker processes). Trained models and all results are versioned
in `results/`; solver caches (`results/cache/`) are not, so on a fresh clone the first evaluation
recomputes the fine references and the test oracle (about 10⁵ solves, roughly an hour on a
12-core CPU).

| Step | Command |
| --- | --- |
| Teacher labels | `uv run python src/learning/imitation_complete.py cibles --un-pas --n 2000 --dossier results/v3/professeur_un_pas` |
| GNN pre-training | `uv run python src/learning/imitation_complete.py apprentissage --dossier results/v3/professeur_un_pas --pertes dure,douce:0.003,regret --tailles 250,500,1000` |
| GNN, PPO fine-tuning | `uv run python src/learning/train.py --init results/v3/professeur_un_pas/model.pt --ecart-init 0.1 --sans-relance --lr 1e-4 --iterations 2000 --budget-minutes 70 --dossier results/v3/ppo_ft` |
| GNN, PPO from scratch | `uv run python src/learning/train.py --sans-relance --iterations 3000 --budget-minutes 43 --dossier results/v3/ppo_residuelle` |
| Per-plate MLP | `uv run python src/learning/train_mlp.py --graine 1` |
| Test-set evaluation | `uv run python src/evaluation/evaluate.py --departs 1,2,3 --aleatoire 16 --gnn ppo_ft=results/v3/ppo_ft/model_meilleur.pt --gnn ppo_residuelle=results/v3/ppo_residuelle/model_meilleur.pt` |
| Final comparison and figures | see [docs/planificateur.md](docs/planificateur.md); poster figures: `uv run python scripts/figures_affiche.py` |

**Repository layout.**

```text
src/
  config.py, parallel.py   configuration (config/v3.json) and worker processes
  problem/                 assembly generator, Gmsh meshing, heat equation, reward
  baselines/               oracle, exhaustive search, H1/H2 rules, planner, calibration
  learning/                contact graph, GNN and MLP policies, PPO, training, teacher imitation
  evaluation/              test-set evaluation, MLP generalization, benchmark
scripts/, plots/           experiments and figures
tests/                     unit tests (physics, energy balance, oracle, policies)
results/, figures/         trained models, metrics and figures
affiche/                   poster (PDF and LaTeX)
docs/                      detailed design notes and reports (in French)
```

## Team

- **Fares Haddar**: problem formulation, simulation environment and reward, oracle, GNN and PPO.
- **Karamba Touré**: per-plate MLP policy, benchmark, project website.
- **Sofiane Moumni**: planner, final comparison, poster.

Project website: <https://hadfares.github.io/RL-FEM/> · Poster:
[affiche/poster_projet_RL.pdf](affiche/poster_projet_RL.pdf)

Built with PyTorch, scikit-fem, Gmsh, NumPy and SciPy.
