import numpy as np
import matplotlib.pyplot as plt
import pickle

# ---- LOAD YOUR LATTICE ----
# change path if needed
with open("saves/res_spikes_PATH_lattice.pkl", "rb") as f:
    lattice = pickle.load(f)   # shape: (P, H, W, T, C)

P, H, W, T, C = lattice.shape

cell_y, cell_x = 2, 0
K = 200

# spike counts per neuron per path
counts = lattice[:, cell_y, cell_x].sum(axis=1)  # (P, C)

# select top K most modulated neurons
mean_counts = counts.mean(axis=0)
delta = np.abs(counts - mean_counts)
top_idx = np.argsort(delta.mean(axis=0))[-K:]

# ---- PLOT ----
ncols = 5
nrows = int(np.ceil(P / ncols))

fig, axes = plt.subplots(nrows, ncols, figsize=(15, 8), sharex=True, sharey=True)
axes = axes.flatten()

for p in range(P):
    ax = axes[p]
    spikes = lattice[p, cell_y, cell_x, :, top_idx]  # (T, K)

    for n in range(K):
        t_spikes = np.where(spikes[:, n] > 0)[0]
        ax.scatter(t_spikes, np.ones_like(t_spikes)*n, s=2)

    ax.set_title(f"P{p}")
    ax.set_ylim(0, K)

for ax in axes[P:]:
    ax.axis("off")

plt.tight_layout()
plt.savefig("small_multiples_raster.png", dpi=300)
print("Saved small_multiples_raster.png")

