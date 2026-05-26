# Blast-GNN-surrogate-model
Graph Neural Network surrogate framework for blast-wave propagation, pressure-field prediction, impulse estimation, and hybrid LS-DYNA coupling for large-scale explosion simulations.

# BlastMeshGraphNet: GNN Surrogates for Blast and Explosion Flow

## Overview

BlastMeshGraphNet is a research prototype for learning graph neural network surrogates of explosion-induced transient flow. It converts CFD or LS-DYNA/ALE simulation outputs into graph data and trains a MeshGraphNet-style model to predict pressure, temperature, and velocity evolution over time.

The project is designed for fast prediction of blast wave propagation, pressure-time histories, impulse, and structural loads in large or geometrically complex domains.

## Key Features

- MeshGraphNet-inspired encode-process-decode architecture.
- PyTorch Geometric implementation for variable-size unstructured meshes.
- Graph construction from mesh connectivity or precomputed edge lists.
- One-step delta-state training.
- Autoregressive rollout inference.
- Differentiable multi-step rollout loss with teacher forcing.
- Pressure history, impulse, and structural load utilities.
- Hybrid LS-DYNA near-field plus GNN far-field workflow support.
- Notebook-style training and validation skeleton.

## Architecture

The surrogate represents a CFD/FEM mesh as a graph:

```text
mesh nodes or cells -> graph nodes
mesh adjacency      -> graph edges
flow fields         -> node features
geometry            -> edge features
```

Each node stores the primitive state:

```text
q = [p, T, u, v, w]
```

Each edge stores relative geometry:

```text
e_ij = [dx, dy, dz, ||dx||]
```

The model predicts a one-step state increment:

```text
q^{n+1} = q^n + F_theta(G^n)
```

For hybrid workflows, LS-DYNA or high-fidelity CFD can model the near-field blast region, while the GNN performs far-field pressure-wave propagation and load prediction.

## Repository Structure

```text
blast_gnn_surrogate.py
    Core PyTorch Geometric implementation: graph construction, dataset loading,
    MeshGraphNet model, training loops, rollout inference, impulse, and load tools.

blast_gnn_notebook_skeleton.py
    VS Code/Jupyter percent-cell notebook skeleton for training, validation,
    rollout inference, pressure histories, and structural load extraction.

covoni_blast_gnn_design.md
    Detailed reverse-engineered design notes from Covoni et al. and an adapted
    industrial blast surrogate strategy.

project_detailed_explanation.md
    Full technical explanation of the project, architecture, data pipeline,
    codebase, training logic, hybrid coupling, scaling, and limitations.

README.md
    Project summary and usage guide.
```

## Installation

Recommended environment:

- Python 3.10 or newer
- PyTorch matching your CUDA version
- PyTorch Geometric
- NumPy
- SciPy
- Matplotlib

Example CPU-oriented setup:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install numpy scipy matplotlib
pip install torch
pip install torch_geometric
```

For GPU training, install PyTorch and PyTorch Geometric using the official wheels that match your CUDA version.

## Dataset Format

Each simulation case is expected as an NPZ file:

```python
np.savez(
    "case_0001.npz",
    pos=pos,                       # float32 [N, 3]
    fields=fields,                 # float32 [T, N, 5], [p, T, u, v, w]
    boundary_mask=boundary_mask,   # bool [N]
    edge_index=edge_index,         # int64 [2, E], optional but recommended
    cells=cells,                   # int [C, K], optional fallback
    node_static=node_static,       # float32 [N, S], optional
)
```

For production-scale meshes, precompute `edge_index` and static geometry features during preprocessing.

## Training

Basic training flow:

```python
from pathlib import Path
from torch_geometric.loader import DataLoader
from blast_gnn_surrogate import (
    BlastNpzDataset,
    MeshGraphNet,
    fit_scalers,
    default_optimizer_and_scheduler,
    train_one_epoch,
    evaluate_one_step,
)

train_cases = sorted(Path("data/train").glob("*.npz"))
val_cases = sorted(Path("data/val").glob("*.npz"))

scalers = fit_scalers(train_cases)
train_ds = BlastNpzDataset(train_cases, scalers=scalers)
val_ds = BlastNpzDataset(val_cases, scalers=scalers)

train_loader = DataLoader(train_ds, batch_size=2, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=1)

sample = train_ds[0]
model = MeshGraphNet(
    node_input_dim=sample.x.shape[-1],
    edge_input_dim=sample.edge_attr.shape[-1],
    latent_dim=64,
    message_passing_steps=15,
).cuda()

optimizer, scheduler = default_optimizer_and_scheduler(model, epochs=260)

for epoch in range(260):
    train_loss = train_one_epoch(model, train_loader, optimizer, "cuda")
    val_loss = evaluate_one_step(model, val_loader, "cuda")
    scheduler.step()
    print(epoch, train_loss, val_loss)
```

## Rollout Inference

The model predicts one time increment at a time. Long time histories are generated autoregressively:

```text
q_hat^0 = q0
q_hat^{n+1} = q_hat^n + F_theta(q_hat^n)
```

Boundary conditions such as rigid-wall zero velocity can be projected after each step.

```python
from blast_gnn_surrogate import make_rollout_template, rollout

template = make_rollout_template(
    pos=pos,
    boundary_mask=boundary_mask,
    scalers=scalers,
    edge_index=edge_index,
)

history = rollout(
    model,
    template,
    q0=fields[0],
    scalers=scalers,
    steps=100,
    device="cuda",
)
```

## Structural Load Prediction

The predicted pressure history can be converted into impulse and structural face forces:

```text
I(t) = integral max(p(t) - p0, 0) dt
F_f(t) = - (p_f(t) - p0) A_f n_f
```

Utilities are provided for:

- positive-phase impulse;
- pressure-to-surface-force conversion;
- pressure slice visualization.

## Future Work

- Conservative flux-based message passing.
- Physics-informed mass, momentum, and energy residual losses.
- Adaptive graph refinement near shocks and walls.
- Multiscale graph neural networks.
- Fourier neural operator and graph neural operator hybrids.
- Sparse graph transformer modules for long-range reflections.
- Multi-GPU graph partitioning and halo exchange.
- Stronger LS-DYNA interface coupling for hybrid near-field/far-field simulation.

## Research Inspiration

This project is inspired by:

> "Application of graph neural networks to predict explosion-induced transient flow"  
> Ginevra Covoni, Francesco Montomoli, Vito L. Tagarielli, Valentina Bisio, Stefano Rossin, and Marco Ruggiero, 2024.

The implementation adapts the MeshGraphNet-style methodology from that work into a PyTorch Geometric research codebase for blast surrogate modeling and hybrid LS-DYNA/GNN workflows.

## Disclaimer

This repository is a research prototype. It is not production-certified blast software and must not be used as the sole basis for safety-critical engineering decisions without independent validation, verification, and review by qualified blast and structural engineering specialists.


