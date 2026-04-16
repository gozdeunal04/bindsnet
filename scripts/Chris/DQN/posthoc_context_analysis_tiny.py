#!/usr/bin/env python3
"""
posthoc_context_analysis_tiny.py

Tiny, post-hoc analysis script for your PATH-context lattice (NO retraining).

Works with:
  (A) one 5-D PKL lattice: (P, H, W, T, C)   <-- your res_spikes_lattice
  (B) two 4-D PKLs:        (H, W, T, C) for A and B  (optional)

What it computes (all at a FIXED cell (y,x)):
  1) Two-path raster (A vs B) + spike-count delta per neuron + count hist overlay
  2) ALL-path overlay raster (selected neurons K)
  3) ALL-path "path vs mean" heatmap (counts, selected neurons)
  4) Similarity matrix across ALL paths (cosine on flattened raster, selected neurons)
  5) CSI vs path index (1 - cosine on spike-count vectors; ref path = 0 by default)
  6) PCA embedding of each path’s raster vector (selected neurons) for separability
  7) Simple selectivity ranking table (top neurons by max deviation across paths)
  8) Optional: per-path population rate summary (mean firing rate across selected neurons)

Outputs into out_dir (default: saves/context_analysis_posthoc_tiny/).

Example:
  python posthoc_context_analysis_tiny.py \
      --lattice saves/res_spikes_PATH_lattice.pkl \
      --cell 2 0 \
      --exc 2000 \
      --topk 200 \
      --pa 0 --pb 1 \
      --out saves/context_analysis_posthoc_tiny

Notes / FIXES in this version:
- Handles P<2 safely:
    * skips cross-path analyses (similarity / CSI curve / path-vs-mean heatmap / PCA-2D)
    * still writes single-path overlay raster + rate summary + selectivity table
- Fixes PCA plotting bug in your pasted code:
    * removed the extra "second figure" that was blank and had wrong title/close order
    * supports 1D PCA (only PC1) when P==1
- Fixes _drop_t0 to work for both 2D and 3D (T,N) or (P,T,N) inputs.
- Avoids meaningless "path-vs-mean" heatmap when P==1 (it is identically zero).
"""

import os
import sys
import pickle as pkl
import argparse
import numpy as np

# Headless-safe matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------ utils ------------------------

def _as_np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

def _ensure_dir(d):
    os.makedirs(d, exist_ok=True)

def _drop_t0(S):
    """
    Drop t=0 along the time axis.
    Accepts:
      - (T, N) -> (T-1, N)
      - (P, T, N) -> (P, T-1, N)
    """
    S = np.asarray(S)
    if S.ndim == 2:
        return S[1:, :] if S.shape[0] > 1 else S
    if S.ndim == 3:
        return S[:, 1:, :] if S.shape[1] > 1 else S
    raise ValueError(f"_drop_t0 expects 2D or 3D. Got shape={S.shape}")

def _flatten_raster(S_TN):
    return np.asarray(S_TN, dtype=np.float32).reshape(-1)

def _cos_sim(u, v, eps=1e-12):
    u = np.asarray(u, dtype=np.float32).ravel()
    v = np.asarray(v, dtype=np.float32).ravel()
    denom = (np.linalg.norm(u) + eps) * (np.linalg.norm(v) + eps)
    c = float(np.dot(u, v) / denom)
    # numeric safety (prevents tiny negatives in CSI due to >1 cosine)
    return float(np.clip(c, -1.0, 1.0))

def _csi_from_counts(cnt_a, cnt_b, eps=1e-12):
    # CSI = 1 - cosine_similarity(counts)
    return 1.0 - _cos_sim(cnt_a, cnt_b, eps=eps)

def _pick_topk_neurons_by_path_variation(S_all_PTN, topk):
    """
    S_all_PTN: (P, T, E)  binary/float
    returns indices sel (K,), score (E,), and cnt (P,E)
    score = max_p |cnt(p) - mean(cnt)| (counts across time)
    """
    cnt = S_all_PTN.sum(axis=1)               # (P, E)
    cnt_mean = cnt.mean(axis=0)               # (E,)
    score = np.max(np.abs(cnt - cnt_mean[None, :]), axis=0)  # (E,)
    k = int(min(max(1, topk), score.size))
    sel = np.argpartition(score, -k)[-k:]
    sel = sel[np.argsort(score[sel])[::-1]]
    return sel, score, cnt

def _plot_raster(ax, S_TN, title, s=1.0, alpha=0.9, color="#1976d2"):
    # Raster scatter: x=time, y=neuron
    S = np.asarray(S_TN)
    t_idx, n_idx = np.nonzero(S > 0)
    ax.clear()
    ax.scatter(t_idx, n_idx, s=s, marker="s", alpha=alpha, color=color)
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def _plot_two_path_core(SAe, SBe, out_dir, pa, pb, cell_yx):
    # SAe,SBe: (T,E)
    SAe = _drop_t0(SAe)
    SBe = _drop_t0(SBe)

    # raster side-by-side
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    _plot_raster(ax[0], SAe, f"Path A (P={pa}) @ cell(y,x)={cell_yx}")
    _plot_raster(ax[1], SBe, f"Path B (P={pb}) @ cell(y,x)={cell_yx}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "two_paths_rasters.png"), dpi=300)
    plt.close(fig)

    # spike count delta per neuron
    cntA = SAe.sum(axis=0)
    cntB = SBe.sum(axis=0)
    dcnt = cntA - cntB

    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(dcnt, lw=0.9)
    ax.set_title("Δ spike count per excitatory neuron (A − B)")
    ax.set_xlabel("Exc neuron index")
    ax.set_ylabel("Δ count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_spike_counts_exc_AminusB.png"), dpi=300)
    plt.close(fig)

    # histogram overlay
    fig, ax = plt.subplots(figsize=(6.5, 3))
    ax.hist(cntA, bins=30, alpha=0.55, label=f"A P={pa}")
    ax.hist(cntB, bins=30, alpha=0.55, label=f"B P={pb}")
    ax.set_title("Exc spike-count distribution (A vs B)")
    ax.set_xlabel("Spike count per neuron")
    ax.set_ylabel("Count")
    ax.legend(framealpha=0.7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "hist_spike_counts_A_vs_B.png"), dpi=300)
    plt.close(fig)

    cos = _cos_sim(_flatten_raster(SAe), _flatten_raster(SBe))
    frac_diff = float((cntA != cntB).mean())

    with open(os.path.join(out_dir, "two_paths_summary.txt"), "w") as f:
        f.write("[TWO-PATH SUMMARY]\n")
        f.write(f"cell(y,x)={cell_yx}\n")
        f.write(f"A P={pa}\n")
        f.write(f"B P={pb}\n")
        f.write(f"cosine_similarity(flattened_raster)={cos:.6f}\n")
        f.write(f"fraction_neurons_with_diff_spike_count={frac_diff:.4f}\n")

def _plot_all_paths_overlay(S_all_PTN, sel, out_dir, cell_yx, path_labels=None):
    """
    S_all_PTN: (P, T, E)
    sel: (K,)
    """
    P, T, E = S_all_PTN.shape
    S_all = S_all_PTN[:, :, sel]  # (P, T, K)

    # overlay raster for all paths (selected neurons indexed 0..K-1)
    colors = plt.cm.tab20(np.linspace(0, 1, max(P, 3)))

    plt.figure(figsize=(14, 6))
    for pid in range(P):
        S = S_all[pid]
        t_idx, n_idx = np.nonzero(S > 0)  # n_idx in 0..K-1
        if len(t_idx) == 0:
            continue
        label = f"P{pid}"
        if path_labels and pid < len(path_labels):
            label = f"P{pid}: {path_labels[pid]}"
        plt.scatter(t_idx, n_idx, s=1.0, marker="s",
                    color=colors[pid], alpha=0.45, label=label)
    plt.gca().invert_yaxis()
    plt.xlabel("Time (ms)")
    plt.ylabel("Selected neuron (0..K-1)")
    plt.title(f"Overlay raster (ALL paths) @ cell(y,x)={cell_yx} | K={len(sel)} | P={P}")
    if P <= 20:
        plt.legend(loc="upper right", fontsize=6, framealpha=0.6, ncol=1)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "overlay_raster_allpaths_selected.png"), dpi=300)
    plt.close()

def _plot_path_vs_mean_heatmap(cnt_PE, sel, out_dir, cell_yx):
    """
    cnt_PE: (P,E) counts
    Meaningful only if P>=2.
    """
    P = cnt_PE.shape[0]
    if P < 2:
        # write a note instead of a meaningless blank heatmap
        with open(os.path.join(out_dir, "path_vs_mean_heatmap_SKIPPED.txt"), "w") as f:
            f.write("Skipped path-vs-mean heatmap because P<2 (only one path).\n")
        return

    cnt_sel = cnt_PE[:, sel]  # (P,K)
    d = cnt_sel - cnt_sel.mean(axis=0, keepdims=True)
    plt.figure(figsize=(12, 4))
    plt.imshow(d, aspect="auto", cmap="bwr")
    plt.colorbar(label="Δ spike count (path − mean)")
    plt.yticks(np.arange(d.shape[0]), [f"P{pid}" for pid in range(d.shape[0])], fontsize=7)
    plt.xlabel("Selected neuron subset index")
    plt.ylabel("Path ID")
    plt.title(f"Path selectivity (counts) @ cell(y,x)={cell_yx} | K={d.shape[1]}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "difference_heatmap_path_vs_mean_selected.png"), dpi=300)
    plt.close()

def _plot_similarity_and_csi(S_all_PTN, sel, out_dir, cell_yx, ref=0):
    """
    Similarity matrix: cosine similarity on flattened rasters (selected neurons)
    CSI: 1 - cosine(count vectors) vs path index (ref path)
    Requires P>=2 to be meaningful.
    """
    P, T, E = S_all_PTN.shape
    if P < 2:
        with open(os.path.join(out_dir, "similarity_CSI_SKIPPED.txt"), "w") as f:
            f.write("Skipped similarity matrix and CSI curve because P<2.\n")
        return

    S_sel = S_all_PTN[:, :, sel]  # (P,T,K)

    # similarity on flattened raster
    sim_mat = np.zeros((P, P), dtype=np.float32)
    flat = [_flatten_raster(S_sel[i]) for i in range(P)]
    for i in range(P):
        for j in range(P):
            sim_mat[i, j] = _cos_sim(flat[i], flat[j])

    plt.figure(figsize=(6.8, 5.8))
    plt.imshow(sim_mat, aspect="equal", vmin=0.0, vmax=1.0, cmap="viridis")
    plt.colorbar(label="Cosine similarity (flattened raster)")
    plt.xticks(np.arange(P), [f"P{k}" for k in range(P)], rotation=90, fontsize=7)
    plt.yticks(np.arange(P), [f"P{k}" for k in range(P)], fontsize=7)
    plt.title(f"All-path similarity (raster cosine) @ cell(y,x)={cell_yx} | K={len(sel)}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "similarity_matrix_allpaths_rastercos.png"), dpi=300)
    plt.close()

    # CSI on count vectors
    cnt_sel = S_sel.sum(axis=1)  # (P,K)
    ref = int(np.clip(ref, 0, P - 1))
    csi = np.zeros(P, dtype=np.float32)
    for j in range(P):
        csi[j] = _csi_from_counts(cnt_sel[ref], cnt_sel[j])

    plt.figure(figsize=(8, 3))
    plt.plot(np.arange(P), csi, marker="o", lw=1.2)
    plt.xticks(np.arange(P), [f"P{k}" for k in range(P)], rotation=90, fontsize=7)
    plt.ylabel("CSI = 1 - cosine(counts)")
    plt.title(f"CSI vs path index (ref=P{ref}) @ cell(y,x)={cell_yx} | K={len(sel)}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "CSI_vs_path_index_refP0.png"), dpi=300)
    plt.close()

    np.save(os.path.join(out_dir, "similarity_matrix_allpaths_rastercos.npy"), sim_mat)
    np.save(os.path.join(out_dir, "CSI_vs_path_index_refP0.npy"), csi)

def _plot_pca_embedding(S_all_PTN, sel, out_dir, cell_yx):
    """
    PCA embedding on each path's raster vector (flattened).
    - If P==1: only PC1 exists -> plot PC1 vs path index and exit.
    - If P>=2: plot PC1 vs PC2 when possible.
    """
    P, T, E = S_all_PTN.shape
    S_sel = S_all_PTN[:, :, sel]  # (P,T,K)
    X = np.stack([_flatten_raster(S_sel[p]) for p in range(P)], axis=0).astype(np.float32)  # (P, T*K)

    # center
    Xc = X - X.mean(axis=0, keepdims=True)

    # PCA via SVD: Xc = U S V^T ; PCs = U S
    U, S, VT = np.linalg.svd(Xc, full_matrices=False)

    if P < 2:
        # Only one sample -> 1D "embedding" is trivial
        Z1 = (U[:, :1] * S[:1]).reshape(-1)
        plt.figure(figsize=(5.5, 5.0))
        plt.scatter(np.arange(P), Z1, s=60)
        plt.xlabel("Path index")
        plt.ylabel("PC1")
        plt.title(f"PCA embedding (P=1; only PC1) @ cell(y,x)={cell_yx} | K={len(sel)}")
        plt.grid(True, alpha=0.25)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "pca_embedding_1d.png"), dpi=300)
        plt.close()
        return

    # try 2D if possible
    ncomp = int(min(2, U.shape[1], S.shape[0]))
    Z = U[:, :ncomp] * S[:ncomp]  # (P,ncomp)

    plt.figure(figsize=(5.5, 5.0))
    if Z.shape[1] < 2:
        plt.scatter(np.arange(P), Z[:, 0], s=60)
        plt.xlabel("Path index")
        plt.ylabel("PC1")
        plt.title(f"PCA embedding (1D) @ cell(y,x)={cell_yx} | K={len(sel)}")
        out_png = os.path.join(out_dir, "pca_embedding_1d.png")
    else:
        plt.scatter(Z[:, 0], Z[:, 1], s=60)
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.title(f"PCA embedding (PC1 vs PC2) @ cell(y,x)={cell_yx} | K={len(sel)}")
        out_png = os.path.join(out_dir, "pca_embedding_2d.png")

    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()

def _save_selectivity_table(score_E, sel, out_dir, topn=30):
    """
    score_E: per-neuron variation score (E,)
    sel: selected indices (K,)
    """
    topn = int(min(max(1, topn), score_E.size))
    idx = np.argsort(score_E)[::-1][:topn]
    with open(os.path.join(out_dir, "top_selective_neurons.txt"), "w") as f:
        f.write("[TOP SELECTIVE NEURONS]\n")
        f.write("rank\tneuron_idx\tscore(max|cnt-mean|)\n")
        for r, n in enumerate(idx, 1):
            f.write(f"{r}\t{n}\t{float(score_E[n]):.6f}\n")
        f.write("\n[NOTE]\n")
        f.write("Higher score => neuron varies more across PATH contexts at the SAME (y,x).\n")
    np.save(os.path.join(out_dir, "selected_neuron_indices.npy"), sel.astype(np.int32))

def _save_rate_summary(S_all_PTN, sel, out_dir):
    """
    Simple per-path mean rate across selected neurons
    """
    P, T, E = S_all_PTN.shape
    S_sel = S_all_PTN[:, :, sel]
    # mean spike probability across selected neurons (since spikes are 0/1-ish)
    rate = S_sel.mean(axis=1).mean(axis=1)  # (P,) mean over time then mean over neurons
    with open(os.path.join(out_dir, "rate_summary.txt"), "w") as f:
        f.write("[RATE SUMMARY]\n")
        f.write("path_id\tmean_spike_prob_over_selected\n")
        for p in range(P):
            f.write(f"{p}\t{float(rate[p]):.6e}\n")


# ------------------------ loading ------------------------

def load_lattice(path):
    with open(path, "rb") as f:
        return pkl.load(f)

def parse_path_labels(txt_path):
    """
    Optional helper: file lines like:
      P0: (2,0)->(0,2)
      P1: (2,0)->(2,3)
    or just any label per line.
    """
    if not txt_path:
        return None
    if not os.path.exists(txt_path):
        return None
    labels = []
    with open(txt_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            labels.append(line)
    return labels if labels else None


# ------------------------ main ------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lattice", type=str, default=None, help="5D PKL: (P,H,W,T,C)")
    ap.add_argument("--latA", type=str, default=None, help="4D PKL A: (H,W,T,C)")
    ap.add_argument("--latB", type=str, default=None, help="4D PKL B: (H,W,T,C)")
    ap.add_argument("--cell", type=int, nargs=2, default=[2, 0], metavar=("Y", "X"))
    ap.add_argument("--exc", type=int, default=2000, help="Excitatory size (slice [:exc])")
    ap.add_argument("--pa", type=int, default=0, help="Path A index (for two-path plots)")
    ap.add_argument("--pb", type=int, default=1, help="Path B index (for two-path plots)")
    ap.add_argument("--topk", type=int, default=200, help="Top-K varying neurons across paths")
    ap.add_argument("--ref", type=int, default=0, help="Reference path id for CSI")
    ap.add_argument("--out", type=str, default="saves/context_analysis_posthoc_tiny")
    ap.add_argument("--path_labels", type=str, default=None, help="Optional txt file of labels per path")
    args = ap.parse_args()

    _ensure_dir(args.out)
    cell_yx = (int(args.cell[0]), int(args.cell[1]))
    y, x = cell_yx
    E = int(args.exc)

    labels = parse_path_labels(args.path_labels)

    # load
    if args.lattice:
        lat = _as_np(load_lattice(args.lattice))
        if lat.ndim != 5:
            raise ValueError(f"--lattice must be 5D (P,H,W,T,C). Got shape={lat.shape}")
        P, H, W, T, C = lat.shape
        if not (0 <= y < H and 0 <= x < W):
            raise IndexError(f"cell {cell_yx} out of bounds for H={H}, W={W}")
        if E > C:
            print(f"[WARN] --exc={E} > C={C}. Using E=C.")
            E = C
        # Extract exc-only: S_all(P,T,E)
        S_all = lat[:, y, x, :, :E]  # (P,T,E)
        S_all = _drop_t0(S_all)      # drop t=0 globally for consistency
    elif args.latA and args.latB:
        A = _as_np(load_lattice(args.latA))
        B = _as_np(load_lattice(args.latB))
        if A.ndim != 4 or B.ndim != 4:
            raise ValueError("latA/latB must be 4D (H,W,T,C).")
        H, W, T, C = A.shape
        if not (0 <= y < H and 0 <= x < W):
            raise IndexError(f"cell {cell_yx} out of bounds for H={H}, W={W}")
        if E > C:
            print(f"[WARN] --exc={E} > C={C}. Using E=C.")
            E = C
        SAe = _drop_t0(A[y, x, :, :E])
        SBe = _drop_t0(B[y, x, :, :E])
        # create fake P=2
        S_all = np.stack([SAe, SBe], axis=0)
    else:
        raise SystemExit("Provide either --lattice OR (--latA and --latB).")

    P, T_eff, E_eff = S_all.shape

    # two-path core plots (only if possible)
    if P >= 2:
        pa = int(np.clip(args.pa, 0, P - 1))
        pb = int(np.clip(args.pb, 0, P - 1))
        _plot_two_path_core(S_all[pa], S_all[pb], args.out, pa, pb, cell_yx)
    else:
        with open(os.path.join(args.out, "two_path_plots_SKIPPED.txt"), "w") as f:
            f.write("Skipped A-vs-B plots because P<2.\n")

    # select neurons across all paths
    sel, score_E, cnt_PE = _pick_topk_neurons_by_path_variation(S_all, args.topk)

    # outputs always meaningful
    _save_selectivity_table(score_E, sel, args.out, topn=30)
    _save_rate_summary(S_all, sel, args.out)

    # overlay raster works for any P>=1
    _plot_all_paths_overlay(S_all, sel, args.out, cell_yx, path_labels=labels)

    # these are only meaningful for P>=2 (guarded inside)
    _plot_path_vs_mean_heatmap(cnt_PE, sel, args.out, cell_yx)
    _plot_similarity_and_csi(S_all, sel, args.out, cell_yx, ref=int(np.clip(args.ref, 0, P - 1)))
    _plot_pca_embedding(S_all, sel, args.out, cell_yx)

    # summary
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write("[POSTHOC TINY SUMMARY]\n")
        f.write(f"cell(y,x)={cell_yx}\n")
        f.write(f"P={P}\n")
        f.write(f"T_eff={T_eff} (t=0 dropped)\n")
        f.write(f"E_exc={E_eff}\n")
        f.write(f"topk={len(sel)}\n")
        f.write("Saved (some may be skipped if P<2):\n")
        f.write("  - two_paths_rasters.png\n")
        f.write("  - delta_spike_counts_exc_AminusB.png\n")
        f.write("  - hist_spike_counts_A_vs_B.png\n")
        f.write("  - overlay_raster_allpaths_selected.png\n")
        f.write("  - difference_heatmap_path_vs_mean_selected.png\n")
        f.write("  - similarity_matrix_allpaths_rastercos.png (+ .npy)\n")
        f.write("  - CSI_vs_path_index_refP0.png (+ .npy)\n")
        f.write("  - pca_embedding_1d.png or pca_embedding_2d.png\n")
        f.write("  - top_selective_neurons.txt\n")
        f.write("  - selected_neuron_indices.npy\n")
        f.write("  - rate_summary.txt\n")

    print(f"[DONE] Wrote posthoc analysis to: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
