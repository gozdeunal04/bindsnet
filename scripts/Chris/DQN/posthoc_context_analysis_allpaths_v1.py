#!/usr/bin/env python3
"""posthoc_context_analysis_v4_allpaths.py

Fast post-hoc context analysis (NO retraining).

Accepts either:
  (A) 5-D PATH lattice PKL: (P, H, W, T, C)
  (B) two 4-D lattices PKLs: (H, W, T, C) for A and B

Key change vs v3:
- Spiking is very sparse, so a full (E x T) difference heatmap often looks blank.
  v4 adds *selection-based* plots: it finds neurons that differ most between A and B
  and plots only those.

Outputs (default: saves/context_analysis_posthoc/)
- difference_raster_heatmap_selected.png
- overlay_raster_selected.png
- CSI_histogram.png
- delta_counts_selected.png
- spikecount_scatter.png
- summary.txt

NEW in this version:
- --allpaths mode (only for 5-D lattice):
    Compare one reference path (ref) against many paths (or all),
    and write the SAME v4 outputs into subfolders:
      outdir/ref{ref}_p{p}/<6 v4 files>

Examples
--------
# Using 5-D lattice (single pair)
python posthoc_context_analysis_v4_allpaths.py --lattice saves/res_spikes_PATH_lattice.pkl --cell 2 0 --pa 0 --pb 1 --exc 2000

# Using 5-D lattice (ref vs all others)
python posthoc_context_analysis_v4_allpaths.py --lattice saves/res_spikes_PATH_lattice.pkl --cell 2 0 --exc 1200 --allpaths --ref 0 --paths all

# Using two 4-D lattices
python posthoc_context_analysis_v4_allpaths.py --pklA saves/pathA.pkl --pklB saves/pathB.pkl --cell 2 0 --exc 2000
"""

import os
import argparse
import pickle
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SAVES_DIR_DEFAULT = "saves"
OUTSUBDIR_DEFAULT = "context_analysis_posthoc"


def _as_numpy(x):
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(x)


def _load_pkl(path: str):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return _as_numpy(obj)


def _find_pkls(base_dir: str):
    pkls = []
    for root, _, files in os.walk(base_dir):
        for fn in files:
            if fn.endswith(".pkl"):
                pkls.append(os.path.join(root, fn))
    pkls.sort(key=lambda p: os.path.getsize(p), reverse=True)
    return pkls


def _classify_lattice(arr):
    shp = getattr(arr, "shape", None)
    if shp is None:
        return ("other", None)
    if len(shp) == 5:
        return ("5d", shp)
    if len(shp) == 4:
        return ("4d", shp)
    return ("other", shp)


def cosine(a, b):
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def _robust_vmax(diff_2d: np.ndarray, default: float = 1.0):
    """Pick a vmax that is not dominated by zeros."""
    nz = np.abs(diff_2d[np.abs(diff_2d) > 0])
    if nz.size == 0:
        return default
    p = float(np.percentile(nz, 99))
    return max(1e-6, p)


def _select_neurons(cntA, cntB, CSI, topk: int, csi_thr: float, min_abs_delta: float):
    delta = cntA - cntB

    sel = set()

    # 1) CSI threshold
    if csi_thr is not None and csi_thr > 0:
        sel.update(np.where(np.abs(CSI) >= float(csi_thr))[0].tolist())

    # 2) absolute delta threshold (spike-count difference)
    if min_abs_delta is not None and min_abs_delta > 0:
        sel.update(np.where(np.abs(delta) >= float(min_abs_delta))[0].tolist())

    # 3) top-K by |delta|
    if topk is not None and topk > 0:
        k = min(int(topk), delta.size)
        idx = np.argpartition(np.abs(delta), -k)[-k:]
        sel.update(idx.tolist())

    # If nothing selected, at least pick top 50 by |delta|
    if not sel:
        k = min(50, delta.size)
        idx = np.argpartition(np.abs(delta), -k)[-k:]
        sel.update(idx.tolist())

    sel = np.array(sorted(sel), dtype=int)
    return sel


def _run_v4_and_save(outdir, SA, SB, y, x, source_desc, topk, csi_thr, min_abs_delta):
    """
    Runs EXACTLY the same analysis/plots as the original v4 script,
    but writes into a chosen outdir (so we can loop all paths safely).
    """
    os.makedirs(outdir, exist_ok=True)

    SA = _as_numpy(SA)
    SB = _as_numpy(SB)

    # SA/SB should be (T, E)
    if SA.ndim != 2 or SB.ndim != 2:
        raise SystemExit(f"[ERROR] Expected SA/SB to be 2-D (T,E). Got SA={SA.shape} SB={SB.shape}")
    if SA.shape != SB.shape:
        raise SystemExit(f"[ERROR] SA/SB shape mismatch: {SA.shape} vs {SB.shape}")

    T, E = SA.shape

    # Metrics
    cntA = SA.sum(axis=0)
    cntB = SB.sum(axis=0)
    delta = cntA - cntB
    CSI = (cntA - cntB) / (cntA + cntB + 1e-9)

    frac_selective = float(np.mean(np.abs(CSI) > 0.2))
    cos_sim = cosine(SA, SB)

    # Sparsity / activity stats
    pA = float(np.mean(SA > 0))
    pB = float(np.mean(SB > 0))
    mean_cntA = float(np.mean(cntA))
    mean_cntB = float(np.mean(cntB))

    # Select informative neurons
    sel = _select_neurons(cntA, cntB, CSI, topk=topk, csi_thr=csi_thr, min_abs_delta=min_abs_delta)

    # ---------------- 1) Difference heatmap (SELECTED neurons only) ----------------
    diff_sel = SA[:, sel] - SB[:, sel]  # (T, K)
    vmax = _robust_vmax(diff_sel.T, default=1.0)

    plt.figure(figsize=(12, 5))
    plt.imshow(diff_sel.T, aspect="auto", cmap="bwr", vmin=-vmax, vmax=vmax)
    plt.colorbar(label="Spike difference (A − B)")
    plt.xlabel("Time")
    plt.ylabel("Selected exc neuron index (subset)")
    plt.title(f"Difference heatmap (selected neurons) @ cell (y,x)=({y},{x}) | K={len(sel)} E={E} T={T}")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "difference_raster_heatmap_selected.png"), dpi=300)
    plt.close()

    # ---------------- 2) Overlay raster (selected neurons) ----------------
    A_sel = SA[:, sel]
    B_sel = SB[:, sel]

    tA, nA = np.nonzero(A_sel > 0)  # t, k
    tB, nB = np.nonzero(B_sel > 0)

    plt.figure(figsize=(12, 5))
    plt.scatter(tA, nA, s=2, marker="s", label="A")
    plt.scatter(tB, nB, s=2, marker="s", label="B")
    plt.gca().invert_yaxis()
    plt.xlabel("Time")
    plt.ylabel("Selected neuron (0..K-1)")
    plt.title(f"Overlay raster (selected neurons) @ cell (y,x)=({y},{x}) | K={len(sel)}")
    plt.legend(loc="upper right", fontsize=9, framealpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "overlay_raster_selected.png"), dpi=300)
    plt.close()

    # ---------------- 3) CSI histogram ----------------
    plt.figure(figsize=(7, 3.5))
    plt.hist(CSI, bins=80, color="black")
    plt.axvline(0, color="red", linestyle="--", linewidth=1)
    plt.xlabel("Context Selectivity Index (CSI)")
    plt.ylabel("Neuron count")
    plt.title("CSI distribution (excitatory channels)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "CSI_histogram.png"), dpi=300)
    plt.close()

    # ---------------- 4) Delta spike-count plot (selected neurons) ----------------
    dsel = delta[sel]
    order = np.argsort(-np.abs(dsel))
    d_sorted = dsel[order]

    plt.figure(figsize=(12, 3.5))
    plt.stem(np.arange(len(d_sorted)), d_sorted)
    plt.axhline(0, color="k", linewidth=0.8)
    plt.xlabel("Selected neurons (sorted by |Δcount|)")
    plt.ylabel("Δ spike count (A − B)")
    plt.title("Spike-count difference for selected neurons")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "delta_counts_selected.png"), dpi=300)
    plt.close()

    # ---------------- 5) Spike-count scatter (all neurons) ----------------
    plt.figure(figsize=(5, 5))
    plt.scatter(cntA, cntB, s=6)
    lim = max(float(np.max(cntA)), float(np.max(cntB)), 1.0)
    plt.plot([0, lim], [0, lim], linestyle="--")
    plt.xlabel("Spike count in A")
    plt.ylabel("Spike count in B")
    plt.title("Per-neuron spike counts (A vs B)")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "spikecount_scatter.png"), dpi=300)
    plt.close()

    # ---------------- summary.txt ----------------
    summary_path = os.path.join(outdir, "summary.txt")
    with open(summary_path, "w") as f:
        f.write("[POST-HOC CONTEXT ANALYSIS SUMMARY]\n")
        f.write(f"Source:\n{source_desc}\n\n")
        f.write(f"Cell (y,x): ({y},{x})\n")
        f.write(f"SA/SB shape: (T={T}, E={E})\n")
        f.write("\n[Activity / sparsity]\n")
        f.write(f"Fraction of ones (A): {pA:.6f}\n")
        f.write(f"Fraction of ones (B): {pB:.6f}\n")
        f.write(f"Mean spike count / neuron (A): {mean_cntA:.3f}\n")
        f.write(f"Mean spike count / neuron (B): {mean_cntB:.3f}\n")
        f.write("\n[Selectivity]\n")
        f.write(f"CSI threshold used: {csi_thr}\n")
        f.write(f"Min |Δcount| used: {min_abs_delta}\n")
        f.write(f"TopK used: {topk}\n")
        f.write(f"Selected neurons: K={len(sel)}\n")
        f.write(f"Fraction context-selective |CSI|>0.2 (all E): {frac_selective:.3f}\n")
        f.write(f"Cosine similarity (state-level): {cos_sim:.4f}\n")

    return {
        "T": T, "E": E,
        "pA": pA, "pB": pB,
        "mean_cntA": mean_cntA, "mean_cntB": mean_cntB,
        "frac_selective": frac_selective,
        "cosine": cos_sim,
        "K": int(len(sel)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--saves", default=SAVES_DIR_DEFAULT)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--cell", nargs=2, type=int, default=[2, 0], metavar=("Y", "X"))
    ap.add_argument("--exc", type=int, default=1200, help="How many excitatory channels are at the front of C")

    ap.add_argument("--lattice", default=None, help="Path to 5-D lattice PKL (P,H,W,T,C)")
    ap.add_argument("--pa", type=int, default=0)
    ap.add_argument("--pb", type=int, default=1)

    ap.add_argument("--pklA", default=None, help="4-D lattice PKL for A (H,W,T,C)")
    ap.add_argument("--pklB", default=None, help="4-D lattice PKL for B (H,W,T,C)")

    ap.add_argument("--auto", action="store_true", help="Auto-search saves/ to find a usable lattice")

    # Selection knobs
    ap.add_argument("--topk", type=int, default=200, help="How many neurons to highlight (by |delta spike count|)")
    ap.add_argument("--csi_thr", type=float, default=0.2, help="CSI threshold for selecting neurons")
    ap.add_argument("--min_abs_delta", type=float, default=1.0, help="Min |cntA-cntB| to select neurons")

    # ---- NEW: all-paths mode (ref vs many) ----
    ap.add_argument("--allpaths", action="store_true",
                    help="Only with --lattice: run ref-vs-many comparisons and save v4 outputs per pair in subfolders.")
    ap.add_argument("--ref", type=int, default=0,
                    help="Reference path index for --allpaths mode.")
    ap.add_argument("--paths", default="all",
                    help="Comma list of paths to compare (e.g. 1,2,3) or 'all' (default). Ignored unless --allpaths.")

    args = ap.parse_args()

    saves_dir = args.saves
    outdir = args.outdir or os.path.join(saves_dir, OUTSUBDIR_DEFAULT)
    os.makedirs(outdir, exist_ok=True)

    y, x = int(args.cell[0]), int(args.cell[1])
    EXC_SIZE = int(args.exc)

    # ---- load data source ----
    source_desc = ""
    if args.lattice:
        lat = _load_pkl(args.lattice)
        kind, shp = _classify_lattice(lat)
        if kind != "5d":
            raise SystemExit(f"[ERROR] --lattice provided but is not 5-D. shape={shp}")
        P, H, W, T, C = lat.shape

        if not (0 <= y < H and 0 <= x < W):
            raise SystemExit(f"[ERROR] cell out of bounds. H={H} W={W} cell={(y,x)}")

        # ---- NEW: allpaths mode ----
        if args.allpaths:
            ref = int(args.ref)
            if not (0 <= ref < P):
                raise SystemExit(f"[ERROR] ref out of bounds. P={P} ref={ref}")

            if args.paths.strip().lower() == "all":
                compare_paths = [p for p in range(P) if p != ref]
            else:
                compare_paths = [int(s) for s in args.paths.split(",") if s.strip() != ""]
                compare_paths = [p for p in compare_paths if p != ref]
                for p in compare_paths:
                    if not (0 <= p < P):
                        raise SystemExit(f"[ERROR] path out of bounds: {p} (P={P})")

            Euse = min(EXC_SIZE, C)
            SA_ref = lat[ref, y, x, :, :Euse]

            # Optional: write a small summary CSV
            summary_csv = os.path.join(outdir, f"summary_ref{ref}_allpaths.csv")
            with open(summary_csv, "w") as fcsv:
                fcsv.write("ref,path,y,x,T,E,K,frac_selective,cosine,p_ref,p_path,mean_cnt_ref,mean_cnt_path,topk,csi_thr,min_abs_delta\n")

                for p in compare_paths:
                    SBp = lat[p, y, x, :, :Euse]
                    pair_outdir = os.path.join(outdir, f"ref{ref}_p{p}")
                    pair_source = f"5-D lattice: {args.lattice} (A=ref{ref}, B=p{p})"

                    metrics = _run_v4_and_save(
                        pair_outdir, SA_ref, SBp, y, x, pair_source,
                        topk=args.topk, csi_thr=args.csi_thr, min_abs_delta=args.min_abs_delta
                    )

                    fcsv.write(
                        f"{ref},{p},{y},{x},{metrics['T']},{metrics['E']},{metrics['K']},"
                        f"{metrics['frac_selective']},{metrics['cosine']},"
                        f"{metrics['pA']},{metrics['pB']},{metrics['mean_cntA']},{metrics['mean_cntB']},"
                        f"{args.topk},{args.csi_thr},{args.min_abs_delta}\n"
                    )

            print("\n[ALLPATHS v4 POST-HOC CONTEXT ANALYSIS RESULTS]")
            print(f"  Lattice: {args.lattice}")
            print(f"  Cell (y,x): ({y},{x})")
            print(f"  Paths: P={P} | ref={ref} | compared={len(compare_paths)}")
            print(f"  Saved under: {outdir}/ref{ref}_p*/ (each contains the same 6 v4 outputs)")
            print(f"  Summary CSV: {summary_csv}")
            return

        # ---- normal single-pair mode on 5-D lattice ----
        PA, PB = int(args.pa), int(args.pb)
        if not (0 <= PA < P and 0 <= PB < P):
            raise SystemExit(f"[ERROR] pa/pb out of bounds. P={P} pa={PA} pb={PB}")
        SA = lat[PA, y, x, :, :min(EXC_SIZE, C)]
        SB = lat[PB, y, x, :, :min(EXC_SIZE, C)]
        source_desc = f"5-D lattice: {args.lattice} (PA={PA}, PB={PB})"

    elif args.pklA and args.pklB:
        A = _load_pkl(args.pklA)
        B = _load_pkl(args.pklB)
        kA, sA = _classify_lattice(A)
        kB, sB = _classify_lattice(B)
        if kA != "4d" or kB != "4d":
            raise SystemExit(f"[ERROR] --pklA/--pklB must be 4-D. got A={sA} B={sB}")
        H, W, T, C = A.shape
        if B.shape != (H, W, T, C):
            raise SystemExit(f"[ERROR] shape mismatch between A and B: {A.shape} vs {B.shape}")
        if not (0 <= y < H and 0 <= x < W):
            raise SystemExit(f"[ERROR] cell out of bounds. H={H} W={W} cell={(y,x)}")
        SA = A[y, x, :, :min(EXC_SIZE, C)]
        SB = B[y, x, :, :min(EXC_SIZE, C)]
        source_desc = f"two 4-D lattices: A={args.pklA}  B={args.pklB}"

    elif args.auto:
        pkls = _find_pkls(saves_dir)
        if not pkls:
            raise SystemExit(f"[ERROR] No PKLs found under {saves_dir}")

        # 1) try 5-D first
        lat5 = None
        lat5_path = None
        for p in pkls:
            try:
                obj = _load_pkl(p)
                kind, _ = _classify_lattice(obj)
                if kind == "5d":
                    lat5 = obj
                    lat5_path = p
                    break
            except Exception:
                continue

        if lat5 is not None:
            P, H, W, T, C = lat5.shape
            PA, PB = int(args.pa), int(args.pb)
            if not (0 <= PA < P and 0 <= PB < P):
                raise SystemExit(f"[ERROR] pa/pb out of bounds. P={P} pa={PA} pb={PB}")
            if not (0 <= y < H and 0 <= x < W):
                raise SystemExit(f"[ERROR] cell out of bounds. H={H} W={W} cell={(y,x)}")
            SA = lat5[PA, y, x, :, :min(EXC_SIZE, C)]
            SB = lat5[PB, y, x, :, :min(EXC_SIZE, C)]
            source_desc = f"AUTO picked 5-D lattice: {lat5_path} (PA={PA}, PB={PB})"
        else:
            # 2) else pick two 4-D lattices
            lat4_paths = []
            lat4_objs = []
            for p in pkls:
                try:
                    obj = _load_pkl(p)
                    kind, _ = _classify_lattice(obj)
                    if kind == "4d":
                        lat4_paths.append(p)
                        lat4_objs.append(obj)
                        if len(lat4_objs) == 2:
                            break
                except Exception:
                    continue
            if len(lat4_objs) < 2:
                raise SystemExit("[ERROR] AUTO mode could not find a 5-D lattice, nor two 4-D lattices.")
            A, B = lat4_objs[0], lat4_objs[1]
            H, W, T, C = A.shape
            if B.shape != (H, W, T, C):
                raise SystemExit(
                    f"[ERROR] AUTO picked mismatched 4-D lattices: {A.shape} vs {B.shape}\n"
                    f"  A={lat4_paths[0]}\n  B={lat4_paths[1]}\n"
                    f"Use explicit --pklA/--pklB instead."
                )
            if not (0 <= y < H and 0 <= x < W):
                raise SystemExit(f"[ERROR] cell out of bounds. H={H} W={W} cell={(y,x)}")
            SA = A[y, x, :, :min(EXC_SIZE, C)]
            SB = B[y, x, :, :min(EXC_SIZE, C)]
            source_desc = f"AUTO picked two 4-D lattices:\n  A={lat4_paths[0]}\n  B={lat4_paths[1]}"

    else:
        raise SystemExit("Provide either --lattice OR --pklA and --pklB, OR use --auto.")

    # ---- Run standard single-pair v4 into outdir ----
    _run_v4_and_save(
        outdir=outdir,
        SA=SA,
        SB=SB,
        y=y,
        x=x,
        source_desc=source_desc,
        topk=args.topk,
        csi_thr=args.csi_thr,
        min_abs_delta=args.min_abs_delta,
    )

    print("\n[POST-HOC CONTEXT ANALYSIS RESULTS]")
    print(f"  Source: {source_desc}")
    print(f"  Cell (y,x): ({y},{x})")
    print(f"\nSaved figures to: {outdir}")
    print("  - difference_raster_heatmap_selected.png")
    print("  - overlay_raster_selected.png")
    print("  - CSI_histogram.png")
    print("  - delta_counts_selected.png")
    print("  - spikecount_scatter.png")
    print("  - summary.txt")


if __name__ == "__main__":
    main()
