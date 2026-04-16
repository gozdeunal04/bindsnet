# v2D_environment7_Pcontexts_ctxPOP.py  (PATH-based, no associate pop by default)
# Mentor-style pipeline with PATH-contexts, strict (y,x) indexing (WIDTH=8, HEIGHT=12),
# warmup → train → eval, GOAL-based Q-learning (PATH only in reservoir/context),
# robust animations (step count + path),
# and precomputed reservoir/GC spikes on a lattice without flipping the maze.
# NOW with:
#   - A REAL context neuron population (N_PATHS neurons, one per path) inside the BindsNET reservoir network
#   - (OPTIONAL) associate neuron population receiving from exc/inh (disabled here: assoc_size=0)
#   - A color-coded motor panel:
#       * Reservoir panel: generic blue raster
#       * Motor panel: neurons color-coded by action group (A0–A3)
#
# - NO maze flip: drawing is handled inside env.plot; we never transpose coordinates.
# - Lattice tensor shape = (N_PATHS, HEIGHT, WIDTH, T, C_res). WIDTH=8, HEIGHT=12 for the Dana map.
# - Context is a separate neuron population (N_PATHS neurons) wired into exc/inh; it encodes which PATH we train.
# - STDP_RL always receives torch.Tensors; fixes numpy/None crashes.
# - Weights are SINGLE GLOBAL weights (shared for all paths):
#       saves/weights/weights_reservoir_to_out_GLOBAL.npy
# - Q-table is GOAL-dependent in *one global dict* (no path, no start):
#       state key = (goal_y, goal_x, y, x)   # <<< CHANGED
# - Global Q-table saved once at the end to:
#       saves/qtables/Qtable_global.pkl
# - NEW: eval-only NEW tasks run in eval_continue mode with a separate step cap
#   controlled by parameter 'max_steps_eval_continue_new' (e.g., 30).
#
# NEW (this version):
#   - Auto Context-Effect Analysis (A): after training/eval, saves figures showing that the SAME (y,x)
#     produces DIFFERENT reservoir spiking under different PATH contexts.

from collections import deque as _dq
from D_environmentnew3_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)
from STDP_Q_Learning import STDP_Q_Learning
from Grid_Cells import GC_Population
from bindsnet.network.monitors import Monitor
from bindsnet.network.topology import Connection
from bindsnet.network.nodes import Input, AdaptiveLIFNodes
from bindsnet.network import Network
# -- Headless-friendly matplotlib
import matplotlib
matplotlib.use("Agg")
from matplotlib.animation import FFMpegWriter, PillowWriter
from matplotlib import animation as _anim
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from itertools import count
import os
import math
import pickle as pkl
import numpy as np
import torch
import time

# -- Headless-friendly matplotlib
import matplotlib
matplotlib.use("Agg")

# ---- BindsNET for the reservoir with context (+ optional associate) populations ----

# ---- Local modules ----

# ---------------- utils / colors ----------------
BLUE = "#1976d2"
GREEN = "#2e7d32"
RED = "#d32f2f"
BLACK = "#111111"


def zeros4():
    return np.zeros(4, dtype=float)


def _to_numpy(arr):
    if torch.is_tensor(arr):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


def _to_time_neuron(spikes_2d, sim_time):
    S = _to_numpy(spikes_2d)
    if S is None:
        return np.zeros((int(sim_time), 1), dtype=float)
    if S.ndim == 1:
        N = S.shape[0]
        out = np.zeros((int(sim_time), N), dtype=float)
        out[-1] = (S > 0).astype(float)
        return out
    if S.ndim != 2:
        S = S.reshape(S.shape[0], -1)
    T, N = S.shape
    if T != sim_time and N == sim_time:
        S = S.T
    return S  # (T, N)


def apply_transparent(ax):
    ax.set_facecolor((1, 1, 1, 0))
    for s in ax.spines.values():
        s.set_alpha(0.3)


def draw_raster(ax, spikes_2d, sim_time, title,drop_t0=True):
    S = _to_time_neuron(spikes_2d, sim_time)
    if drop_t0 and S.shape[0] > 1:
        S = S[1:]
        sim_time = sim_time - 1
    S =S[:, 1:]    #remove neuron 0
    tx, ny = np.nonzero(S.T > 0)
    keep = (ny != 0)
    tx, ny = tx[keep], ny[keep] - 1
    ax.clear()
    apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")
    ax.set_title(title, color=BLACK)


def draw_empty_raster(ax, title):
    ax.clear()
    apply_transparent(ax)
    ax.set_title(title, color=BLACK)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")

# ===== colored motor raster (groups per action) =====


def draw_motor_raster(ax, spikes_2d, sim_time, title, num_actions=4):
    """Like draw_raster, but color-codes neuron groups by action."""
    S = _to_time_neuron(spikes_2d, sim_time)   # (T, N)
    if S is None:
        draw_empty_raster(ax, title)
        return

    if S.ndim != 2:
        S = S.reshape(S.shape[0], -1)
    T, N = S.shape

    ax.clear()
    apply_transparent(ax)

    # colors per action (consistent)
    colors = ["#d32f2f", "#1976d2", "#2e7d32", "#ff9800"]  # red, blue, green, orange

    group_size = max(1, N // num_actions)

    for a in range(num_actions):
        start = a * group_size
        end = N if a == num_actions - 1 else min(N, (a + 1) * group_size)
        if start >= N:
            continue

        sub = S[:, start:end]                # (T, group_size)
        n_rel, t_idx = np.nonzero(sub.T > 0)  # (neuron-in-group idx, time idx)
        if len(t_idx) == 0:
            continue

        ny = start + n_rel  # global neuron indices
        tx = t_idx          # time indices

        ax.scatter(tx, ny, s=0.8, c=colors[a % len(colors)], marker="s", label=f"A{a}")

    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")
    ax.set_title(title, color=BLACK)

    if N > 0:
        ax.legend(loc="upper right", fontsize=6, framealpha=0.5)

# ===================== AUTO CONTEXT EFFECT ANALYSIS (A) =====================


def _ctx_as_np(x):
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _ctx_cosine(a, b, eps=1e-12):
    a = np.asarray(a, dtype=np.float32).ravel()
    b = np.asarray(b, dtype=np.float32).ravel()
    na = float(np.linalg.norm(a)) + eps
    nb = float(np.linalg.norm(b)) + eps
    return float(np.dot(a, b) / (na * nb))


def run_context_effect_analysis(
    res_spikes_lattice,
    PATH2ID,
    TASKS,
    SIM_TIME,
    EXC_SIZE,
    out_dir="saves/context_analysis",
    cell_yx=None,
    pairA=None,
    pairB=None,
):
    """
    Proves: SAME (y,x) -> DIFFERENT reservoir spiking under DIFFERENT PATH contexts.
    Saves:
      - same_cell_two_paths_rasters.png
      - delta_spike_counts_exc.png
      - spikecount_hist_overlay.png
    """
    os.makedirs(out_dir, exist_ok=True)

    # Auto-pick two tasks with SAME start, different goals (if not provided)
    if pairA is None or pairB is None:
        by_start = {}
        for (s, g) in TASKS:
            s = tuple(s)
            g = tuple(g)
            by_start.setdefault(s, []).append((s, g))
        starts = [s for s, lst in by_start.items() if len(lst) >= 2]
        if starts:
            s0 = starts[0]
            pairA = by_start[s0][0]
            pairB = by_start[s0][1]
        else:
            if len(TASKS) < 2:
                print("[CTX-ANALYSIS] Need at least 2 tasks.")
                return False
            pairA = (tuple(TASKS[0][0]), tuple(TASKS[0][1]))
            pairB = (tuple(TASKS[1][0]), tuple(TASKS[1][1]))

    if cell_yx is None:
        cell_yx = tuple(pairA[0])  # default: start cell

    keyA = (tuple(pairA[0]), tuple(pairA[1]))
    keyB = (tuple(pairB[0]), tuple(pairB[1]))
    if keyA not in PATH2ID or keyB not in PATH2ID:
        print(
            f"[CTX-ANALYSIS] Missing PATH2ID keys. keyA in={keyA in PATH2ID}, keyB in={keyB in PATH2ID}")
        return False

    PA = PATH2ID[keyA]
    PB = PATH2ID[keyB]
    y, x = int(cell_yx[0]), int(cell_yx[1])

    SA = _ctx_as_np(res_spikes_lattice[PA, y, x])  # (T, C_res)
    SB = _ctx_as_np(res_spikes_lattice[PB, y, x])

    # Exc-only for clarity
    SAe = SA[:, :EXC_SIZE]
    SBe = SB[:, :EXC_SIZE]

    # Raster plot (exc-only)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    draw_raster(ax[0], SAe, SIM_TIME,
                f"Cell(y,x)={cell_yx}\nA: {pairA[0]}→{pairA[1]}  P={PA}")
    draw_raster(ax[1], SBe, SIM_TIME,
                f"Cell(y,x)={cell_yx}\nB: {pairB[0]}→{pairB[1]}  P={PB}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "same_cell_two_paths_rasters.png"), dpi=220)
    plt.close(fig)

    # Δ spike count per neuron
    cntA = SAe.sum(axis=0)
    cntB = SBe.sum(axis=0)
    dcnt = cntA - cntB

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(dcnt, lw=0.9)
    ax.set_title("Δ spike count per excitatory neuron (A − B)")
    ax.set_xlabel("Exc neuron index")
    ax.set_ylabel("Δ count")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "delta_spike_counts_exc.png"), dpi=220)
    plt.close(fig)

    # Histogram overlay
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(cntA, bins=30, alpha=0.55, label="A")
    ax.hist(cntB, bins=30, alpha=0.55, label="B")
    ax.set_title("Exc spike-count distribution")
    ax.set_xlabel("Spike count (per neuron)")
    ax.set_ylabel("Count")
    ax.legend(framealpha=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "spikecount_hist_overlay.png"), dpi=220)
    plt.close(fig)

    cos = _ctx_cosine(SAe, SBe)
    frac_diff = float((cntA != cntB).mean())

    print("\n[CTX-ANALYSIS]")
    print(f"  cell(y,x)={cell_yx}")
    print(f"  A: {pairA[0]}→{pairA[1]}  P={PA}")
    print(f"  B: {pairB[0]}→{pairB[1]}  P={PB}")
    print(f"  cosine similarity (flattened raster): {cos:.6f}")
    print(f"  fraction exc neurons with different spike-count: {frac_diff:.4f}")
    print(f"  saved figures -> {out_dir}\n")

    return True
# =======================================================================


def _make_writer(out_base: str, fps: int = 20, bitrate: int = 1800):
    def _has_ffmpeg():
        try:
            return getattr(_anim.writers, "is_available",
                           getattr(_anim.writers, "isAvailable", lambda x: False))("ffmpeg")
        except Exception:
            return False
    if _has_ffmpeg():
        return FFMpegWriter(fps=fps, bitrate=bitrate), f"{out_base}.mp4"
    else:
        return PillowWriter(fps=max(5, int(fps * 0.75))), f"{out_base}.gif"


def _solidify_bg_for_gif(fig, axes, maze_ax, writer):
    try:
        from matplotlib.animation import PillowWriter as _PW
        if isinstance(writer, _PW):
            fig.patch.set_alpha(1.0)
            fig.patch.set_facecolor("white")
            for ax in axes:
                if ax is maze_ax:
                    continue
                ax.set_facecolor("white")
                for s in ax.spines.values():
                    s.set_alpha(1.0)
    except Exception:
        pass


def set_xy_index_ticks(ax, WIDTH=8, HEIGHT=12):
    ax.set_xlim(-0.5, WIDTH - 0.5)
    ax.set_xticks(np.arange(0, WIDTH, 1))
    ax.set_xticklabels([str(i) for i in range(WIDTH)])
    ax.set_ylim(HEIGHT - 0.5, -0.5)
    ax.set_yticks(np.arange(0, HEIGHT, 1))
    ax.set_yticklabels([str(i) for i in range(HEIGHT)])
    ax.set_aspect("equal")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.tick_params(bottom=True, top=False, labelbottom=True, left=True, labelleft=True)
    ax.grid(True, which="major", linestyle=":", linewidth=0.4, alpha=0.35)


# -------------------- LIVE weights scan + auto-pick --------------------


def _densify(x):
    try:
        if hasattr(x, "layout") and str(x.layout).endswith("sparse"):
            x = x.to_dense()
    except Exception:
        pass
    return x


def _safe_to_numpy(x):
    x = _densify(x)
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    return np.asarray(x)


def _is_2d_array(x):
    try:
        s = tuple(getattr(x, "shape", ()))
        return len(s) == 2 and s[0] > 0 and s[1] > 0
    except Exception:
        return False


def _iter_weight_candidates(model, max_nodes=5000, max_depth=3):
    seen_ids = set()
    q = _dq([(model, "model", 0)])
    nodes = 0

    def _enqueue(obj, label, depth):
        nonlocal nodes
        if obj is None:
            return
        oid = id(obj)
        if oid in seen_ids:
            return
        seen_ids.add(oid)
        nodes += 1
        if nodes > max_nodes:
            return
        q.append((obj, label, depth))

    while q:
        obj, path, depth = q.popleft()
        if _is_2d_array(obj):
            def _fetch(o=obj):
                return _safe_to_numpy(o)
            yield path, _fetch
        if depth >= max_depth:
            continue
        if hasattr(obj, "value") and _is_2d_array(getattr(obj, "value")):
            def _fv(o=obj):
                return _safe_to_numpy(o.value)
            yield f"{path}.value", _fv
        if isinstance(obj, dict):
            for k, v in list(obj.items())[:64]:
                _enqueue(v, f"{path}[{repr(k)}]", depth + 1)
            continue
        if isinstance(obj, (list, tuple)):
            for i, v in enumerate(list(obj)[:64]):
                _enqueue(v, f"{path}[{i}]", depth + 1)
        if hasattr(obj, "__dict__"):
            for aname, aval in list(vars(obj).items())[:128]:
                _enqueue(aval, f"{path}.{aname}", depth + 1)
                if hasattr(aval, "w") and _is_2d_array(getattr(aval, "w")):
                    def _fw(a=obj, n=aname):
                        return _safe_to_numpy(getattr(getattr(a, n), "w"))
                    yield f"{path}.{n}.w", _fw  # type: ignore[name-defined]


_PREFER = ("weights", "exc_out", "w_exc_out", "out_weight")
_DEPRIO = ("mask", "in_out_mask")


def _pref_rank(label: str):
    low = any(p in label for p in _PREFER)
    high = any(p in label for p in _DEPRIO)
    if low and not high:
        return 0
    if high and not low:
        return 2
    return 1


def build_weight_resolver(model, out_size, delta_eps=1e-12,
                          log_source_changes=True, force_label=None, debug_scan_on_start=True):
    if debug_scan_on_start:
        print("[weights-scan] 2-D tensors under STDP_Q_Learning:")
        printed = set()
        for label, fetch in _iter_weight_candidates(model):
            if label in printed:
                continue
            printed.add(label)
            try:
                W0 = fetch()
                shp = tuple(getattr(W0, "shape", ()))
                print(f"  - {label:<60} shape={shp}")
            except Exception as e:
                print(f"  - {label:<60} (error: {e})")
        if not printed:
            print("  (no 2-D tensors found)")

    state = {"prev_by_label": {}, "selected": None}

    def _shape_flag(M):
        s = tuple(getattr(M, "shape", ()))
        if len(s) != 2 or s[0] <= 0 or s[1] <= 0:
            return False, False
        if s[1] == out_size:
            return True, False
        if s[0] == out_size:
            return True, True
        return False, False

    def _fetch_by_label(lbl):
        for label, fetch in _iter_weight_candidates(model):
            if label == lbl:
                W = fetch()
                ok, Tf = _shape_flag(W)
                if ok:
                    return W, Tf
                raise ValueError(f"forced label shape mismatch: {lbl}")
        raise KeyError(f"forced weight label not found: {lbl}")

    def get_live_W_dyn():
        # forced
        if force_label is not None and state.get("_forced_failed", False) is False:
            try:
                Wf, Tf = _fetch_by_label(force_label)
                state["prev_by_label"][force_label] = Wf.copy()
                if state["selected"] is None or state["selected"][0] != force_label:
                    state["selected"] = (force_label, Tf)
                    if log_source_changes:
                        print(f"WEIGHT SRC (forced) -> {force_label} (transpose={Tf})")
                return Wf, Tf, force_label
            except Exception as e:
                print(f"WARNING: forced weight label failed: {e}")
                state["_forced_failed"] = True

        # auto
        best = None
        found_any = False
        for label, fetch in _iter_weight_candidates(model):
            try:
                W = fetch()
                ok, Tflag = _shape_flag(W)
                if not ok:
                    continue
                found_any = True
                prev = state["prev_by_label"].get(label)
                if prev is None or prev.shape != W.shape:
                    delta = math.inf
                else:
                    diff = np.abs(W - prev)
                    delta = float(np.sum(diff > float(delta_eps)))
                state["prev_by_label"][label] = W.copy()
                rank = _pref_rank(label)
                score = (rank, -delta, len(label))
                if (best is None) or (score < best[0]):
                    best = (score, label, W, Tflag)
            except Exception:
                continue
        if not found_any:
            return None, False, None

        if best is None and state["selected"] is not None:
            label0, T0 = state["selected"]
            try:
                W0, Tflag0 = _fetch_by_label(label0)
                best = ((_pref_rank(label0), 0, len(label0)), label0, W0, Tflag0)
            except Exception:
                pass

        if best is not None:
            _score, best_label, best_W, best_T = best
            if state["selected"] is None or state["selected"][0] != best_label:
                state["selected"] = (best_label, best_T)
                if log_source_changes:
                    print(f"WEIGHT SRC -> {best_label} (transpose={best_T})")
            return best_W, best_T, best_label

        return None, False, None

    return get_live_W_dyn

# ------------------ (legacy) quadrant helpers (no longer used for Q) ------------------


def context_id_for(y: int, x: int, HEIGHT: int, WIDTH: int) -> int:
    # Kept for compatibility, but not used in PATH-based logic anymore.
    y_mid = HEIGHT // 2
    x_mid = WIDTH // 2
    top = (y < y_mid)
    left = (x < x_mid)
    return (0 if top and left else
            1 if top and not left else
            2 if not top and left else
            3)


def context_one_hot(P: int) -> np.ndarray:
    vec = np.zeros(4, dtype=np.float32)
    if 0 <= P < 4:
        vec[P] = 1.0
    return vec

# NEW: GOAL-conditioned Q-state (no path, no quadrant)   # <<< CHANGED


def make_q_state(coords_yx, goal_yx, path_id):      # <<< CHANGED (path_id kept but ignored)
    """
    Build a GOAL-conditioned state key for the Q-table.
    Key format: (goal_y, goal_x, y, x)
    - goal_y, goal_x : target location
    - y, x           : current agent location
    NOTE: path_id is ignored here on purpose (Q-table is goal-only).  # <<< CHANGED
    """
    y, x = int(coords_yx[0]), int(coords_yx[1])
    gy, gx = int(goal_yx[0]), int(goal_yx[1])
    return (gy, gx, y, x)

def _flatten_raster(S_TK):
    # S_TK: (T, K) binary/float spikes
    return np.asarray(S_TK, dtype=np.float32).reshape(-1)

def _cos_sim(u, v, eps=1e-12):
    u = np.asarray(u, dtype=np.float32).ravel()
    v = np.asarray(v, dtype=np.float32).ravel()
    return float(np.dot(u, v) / ((np.linalg.norm(u) + eps) * (np.linalg.norm(v) + eps)))

def _csi_from_counts(cnt_a, cnt_b, eps=1e-12):
    """
    CSI-like index using spike-count vectors (per neuron):
      CSI = 1 - cosine_similarity(counts)
    Range ~ [0..2], but typically [0..1] if nonnegative + similar scale.
    """
    cos = _cos_sim(cnt_a, cnt_b, eps=eps)
    return 1.0 - cos

def run_overlay_all_paths_posthoc(
    res_spikes_lattice,
    PATH_LIST,
    SIM_TIME,
    EXC_SIZE,
    out_dir="saves/context_analysis",
    cell_yx=(2, 0),
    topk=200,
    compute_raster_cos=False,   # NEW: optional, slower but still memory-safe
    raster_marker_size=8.0,
    raster_alpha=0.65,
    raster_marker="s"
):
    """
    MEMORY-SAFE version:
      - never builds S_all = (P,T,E)
      - uses spike-count matrix cnt = (P,E) for selection + heatmaps + counts similarity
      - does a second streaming pass only for selected neurons to render overlay raster
    Outputs:
      overlay_raster_allpaths_selected.png
      difference_heatmap_path_vs_mean_selected.png
      similarity_matrix_allpaths_countscos.png
      CSI_vs_path_index_refP0.png
      (optional) similarity_matrix_allpaths_rastercos.png
      summary_allpaths.txt + npy arrays
    """
    os.makedirs(out_dir, exist_ok=True)
    y, x = int(cell_yx[0]), int(cell_yx[1])

    P = int(res_spikes_lattice.shape[0])
    T_eff = int(SIM_TIME - 1)  # drop t=0 like before

    # -------- PASS 1: counts only (P,E) --------
    cnt = np.zeros((P, EXC_SIZE), dtype=np.float32)
    for pid in range(P):
        S = _ctx_as_np(res_spikes_lattice[pid, y, x])   # (T, C_res)
        SAe = S[1:, :EXC_SIZE]                          # drop t=0; exc only
        cnt[pid] = SAe.sum(axis=0).astype(np.float32)

    # neuron selectivity score across paths (same logic as before, but counts-only)
    cnt_mean = cnt.mean(axis=0)
    score = np.max(np.abs(cnt - cnt_mean[None, :]), axis=0)  # (E,)

    k = min(int(topk), score.size)
    sel = np.argpartition(score, -k)[-k:]
    sel = sel[np.argsort(score[sel])[::-1]]
    K = len(sel)

    # -------- 1) overlay raster (STREAMING PASS 2) --------
    colors = plt.cm.tab20(np.linspace(0, 1, max(P, 3)))
    plt.figure(figsize=(14, 6))
    overlay_data = {
        "cell_yx":(y,x),
        "K": int(K),
        "P": int(P),
        "sel": np.asarray(sel, dtype=np.int32),
        "path_list": PATH_LIST,
        "series": [],
    }
    for pid in range(P):
        S = _ctx_as_np(res_spikes_lattice[pid, y, x])
        SAe_sel = S[1:, sel]  # (T_eff, K)

        t_idx, n_idx = np.nonzero(SAe_sel > 0)  # time, neuron-in-K
        if len(t_idx) == 0:
            overlay_data["series"].append({
                "pid": pid,
                "t_idx": np.array([], dtype=np.int32),
                "n_idx": np.array([], dtype=np.int32),
            })
            continue

        overlay_data["series"].append({
            "pid": pid,
            "t_idx": np.asarray(t_idx, dtype=np.int32),
            "n_idx": np.asarray(n_idx, dtype=np.int32),
        })

        plt.scatter(
            t_idx, n_idx,
            s=1.0, marker="s", color=colors[pid], alpha=0.45,
            label=f"P{pid}: {PATH_LIST[pid][0]}→{PATH_LIST[pid][1]}" if pid < len(PATH_LIST) else f"P{pid}"
        )

    plt.gca().invert_yaxis()
    plt.xlim(0, T_eff)
    plt.xlabel("Time (ms)")
    plt.ylabel("Selected neuron (0..K-1)")
    plt.title(f"Overlay raster (ALL paths) @ cell(y,x)=({y},{x}) | K={K} | P={P}")
    plt.legend(loc="upper right", fontsize=6, framealpha=0.6, ncol=1)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "overlay_raster_allpaths_selected.png"), dpi=300)
    plt.close()
    with open(os.path.join(out_dir, "overlay_raster_data.pkl"), "wb") as f:
        pkl.dump(overlay_data, f)
    # -------- 2) difference heatmap: path counts minus mean (selected neurons) --------
    cnt_sel = cnt[:, sel]  # (P,K)
    d = cnt_sel - cnt_sel.mean(axis=0, keepdims=True)

    plt.figure(figsize=(12, 4))
    plt.imshow(d, aspect="auto", cmap="bwr")
    plt.colorbar(label="Δ spike count (path − mean)")
    plt.yticks(np.arange(P), [f"P{pid}" for pid in range(P)], fontsize=7)
    plt.xlabel("Selected neuron subset index")
    plt.ylabel("Path ID")
    plt.title(f"Path selectivity (counts) @ cell(y,x)=({y},{x}) | K={K}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "difference_heatmap_path_vs_mean_selected.png"), dpi=300)
    plt.close()

    # -------- 3) similarity matrix using COUNTS cosine (fast + safe) --------
    sim_counts = np.zeros((P, P), dtype=np.float32)
    for i in range(P):
        for j in range(P):
            sim_counts[i, j] = _cos_sim(cnt_sel[i], cnt_sel[j])

    plt.figure(figsize=(6.5, 5.5))
    plt.imshow(sim_counts, aspect="equal", vmin=0.0, vmax=1.0, cmap="viridis")
    plt.colorbar(label="Cosine similarity (counts on selected neurons)")
    plt.xticks(np.arange(P), [f"P{k}" for k in range(P)], rotation=90, fontsize=7)
    plt.yticks(np.arange(P), [f"P{k}" for k in range(P)], fontsize=7)
    plt.title(f"All-path similarity (COUNT cosine) @ cell(y,x)=({y},{x}) | K={K}")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "similarity_matrix_allpaths_countscos.png"), dpi=300)
    plt.close()

    np.save(os.path.join(out_dir, "similarity_matrix_allpaths_countscos.npy"), sim_counts)

    # -------- 4) CSI vs path index (ref=P0) using counts --------
    ref = 0
    csi_vs = np.zeros(P, dtype=np.float32)
    for j in range(P):
        csi_vs[j] = _csi_from_counts(cnt_sel[ref], cnt_sel[j])

    plt.figure(figsize=(8, 3))
    plt.plot(np.arange(P), csi_vs, marker="o", lw=1.2)
    plt.xticks(np.arange(P), [f"P{k}" for k in range(P)], rotation=90, fontsize=7)
    plt.ylabel("CSI = 1 - cosine(counts)")
    plt.title(f"CSI vs path index (ref=P{ref}) @ cell(y,x)=({y},{x}) | K={K}")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "CSI_vs_path_index_refP0.png"), dpi=300)
    plt.close()

    np.save(os.path.join(out_dir, "CSI_vs_path_index_refP0.npy"), csi_vs)

    # -------- OPTIONAL: raster cosine similarity matrix (still safe, but slower) --------
    if compute_raster_cos:
        sim_raster = np.zeros((P, P), dtype=np.float32)
        # Preload flattened rasters for each path on selected neurons (T_eff*K) only
        flat = []
        for i in range(P):
            S = _ctx_as_np(res_spikes_lattice[i, y, x])
            flat.append(_flatten_raster(S[1:, sel]))
        for i in range(P):
            for j in range(P):
                sim_raster[i, j] = _cos_sim(flat[i], flat[j])

        plt.figure(figsize=(6.5, 5.5))
        plt.imshow(sim_raster, aspect="equal", vmin=0.0, vmax=1.0, cmap="viridis")
        plt.colorbar(label="Cosine similarity (flattened raster on selected neurons)")
        plt.xticks(np.arange(P), [f"P{k}" for k in range(P)], rotation=90, fontsize=7)
        plt.yticks(np.arange(P), [f"P{k}" for k in range(P)], fontsize=7)
        plt.title(f"All-path similarity (RASTER cosine) @ cell(y,x)=({y},{x}) | K={K}")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "similarity_matrix_allpaths_rastercos.png"), dpi=300)
        plt.close()

        np.save(os.path.join(out_dir, "similarity_matrix_allpaths_rastercos.npy"), sim_raster)

    # -------- summary --------
    with open(os.path.join(out_dir, "summary_allpaths.txt"), "w") as f:
        f.write("[POSTHOC ALL-PATH OVERLAY | MEMORY-SAFE]\n")
        f.write(f"cell(y,x)=({y},{x})\n")
        f.write(f"P={P} paths\n")
        f.write(f"EXC_SIZE={EXC_SIZE}\n")
        f.write(f"Selected neurons K={K}\n")
        f.write("Saved:\n")
        f.write("  - overlay_raster_allpaths_selected.png\n")
        f.write("  - difference_heatmap_path_vs_mean_selected.png\n")
        f.write("  - similarity_matrix_allpaths_countscos.png\n")
        f.write("  - CSI_vs_path_index_refP0.png\n")
        if compute_raster_cos:
            f.write("  - similarity_matrix_allpaths_rastercos.png\n")

    return True

# ------------------ BindsNET reservoir with context (+ optional associate) populations ------------------


class ContextReservoir:
    """Small BindsNET network with GC + PATH-context (+ optional associate) populations."""

    def __init__(self,
                 N_in: int,
                 EXC_SIZE: int, INH_SIZE: int, ASSOC_SIZE: int,
                 CTX_SIZE: int,
                 w_in_exc: np.ndarray, w_in_inh: np.ndarray,
                 w_exc_exc: np.ndarray, w_exc_inh: np.ndarray,
                 w_inh_exc: np.ndarray, w_inh_inh: np.ndarray,
                 w_ctx_exc: np.ndarray, w_ctx_inh: np.ndarray,
                 w_exc_assoc: np.ndarray = None, w_inh_assoc: np.ndarray = None,
                 hyper_params: dict = None):
        self.N_in = int(N_in)
        self.EXC = int(EXC_SIZE)
        self.INH = int(INH_SIZE)
        self.ASSOC = int(ASSOC_SIZE)
        self.CTX = int(CTX_SIZE)
        self.hp = dict(hyper_params or {})

        # Nodes
        self.net = Network(dt=1.0)
        self.inp_gc = Input(n=self.N_in)
        # PATH-context population (one neuron per path)
        self.inp_ctx = Input(n=self.CTX)
        self.exc = AdaptiveLIFNodes(
            n=self.EXC,
            refrac=self.hp.get("exc_refrac", 1),
            reset=self.hp.get("exc_reset", -64),
            thresh=self.hp.get("exc_thresh", -49),
            tc_decay=self.hp.get("exc_tc_decay", 20),
            tc_theta_decay=self.hp.get("exc_tc_theta_decay", 10_000),
            theta_plus=self.hp.get("exc_theta_plus", 0),
        )
        self.inh = AdaptiveLIFNodes(
            n=self.INH,
            refrac=self.hp.get("inh_refrac", 1),
            reset=self.hp.get("inh_reset", -64),
            thresh=self.hp.get("inh_thresh", -60),
            tc_decay=self.hp.get("inh_tc_decay", 10_000),
            tc_theta_decay=self.hp.get("inh_tc_theta_decay", 10_000),
            theta_plus=self.hp.get("inh_theta_plus", 0),
        )

        # Optional associate population (receives from exc/inh). Disabled when ASSOC_SIZE=0.
        self.assoc = None
        if self.ASSOC > 0:
            self.assoc = AdaptiveLIFNodes(
                n=self.ASSOC,
                refrac=self.hp.get("assoc_refrac", self.hp.get("exc_refrac", 1)),
                reset=self.hp.get("assoc_reset", self.hp.get("exc_reset", -64)),
                thresh=self.hp.get("assoc_thresh", self.hp.get("exc_thresh", -49)),
                tc_decay=self.hp.get("assoc_tc_decay", self.hp.get("exc_tc_decay", 20)),
                tc_theta_decay=self.hp.get("assoc_tc_theta_decay",
                                           self.hp.get("exc_tc_theta_decay", 10_000)),
                theta_plus=self.hp.get(
                    "assoc_theta_plus", self.hp.get("exc_theta_plus", 0)),
            )

        # Register layers
        self.net.add_layer(self.inp_gc, name="inp_gc")
        self.net.add_layer(self.inp_ctx, name="inp_ctx")
        self.net.add_layer(self.exc, name="exc")
        self.net.add_layer(self.inh, name="inh")
        if self.assoc is not None:
            self.net.add_layer(self.assoc, name="assoc")

        # Connections (convert to torch)
        def _conn(src, dst, w):
            wT = torch.tensor(w, dtype=torch.float32)
            return Connection(source=src, target=dst, w=wT)

        # GC → exc/inh
        self.c_in_exc = _conn(self.inp_gc, self.exc, w_in_exc)
        self.c_in_inh = _conn(self.inp_gc, self.inh, w_in_inh)
        # PATH-context → exc/inh
        self.c_ctx_exc = _conn(self.inp_ctx, self.exc, w_ctx_exc)
        self.c_ctx_inh = _conn(self.inp_ctx, self.inh, w_ctx_inh)
        # recurrent exc/inh
        self.c_exc_exc = _conn(self.exc, self.exc, w_exc_exc)
        self.c_exc_inh = _conn(self.exc, self.inh, w_exc_inh)
        self.c_inh_exc = _conn(self.inh, self.exc, w_inh_exc)
        self.c_inh_inh = _conn(self.inh, self.inh, w_inh_inh)

        # Associate connections (exc/inh → assoc), only if assoc exists
        if self.assoc is not None:
            if w_exc_assoc is not None:
                self.c_exc_assoc = _conn(self.exc, self.assoc, w_exc_assoc)
                self.net.add_connection(self.c_exc_assoc, source="exc", target="assoc")
            if w_inh_assoc is not None:
                self.c_inh_assoc = _conn(self.inh, self.assoc, w_inh_assoc)
                self.net.add_connection(self.c_inh_assoc, source="inh", target="assoc")

        # Add connections
        self.net.add_connection(self.c_in_exc, source="inp_gc", target="exc")
        self.net.add_connection(self.c_in_inh, source="inp_gc", target="inh")
        self.net.add_connection(self.c_ctx_exc, source="inp_ctx", target="exc")
        self.net.add_connection(self.c_ctx_inh, source="inp_ctx", target="inh")
        self.net.add_connection(self.c_exc_exc, source="exc", target="exc")
        self.net.add_connection(self.c_exc_inh, source="exc", target="inh")
        self.net.add_connection(self.c_inh_exc, source="inh", target="exc")
        self.net.add_connection(self.c_inh_inh, source="inh", target="inh")

        # Monitors
        self.m_exc = Monitor(self.exc, state_vars=("s",), time=None)
        self.m_inh = Monitor(self.inh, state_vars=("s",), time=None)
        self.net.add_monitor(self.m_exc, name="m_exc")
        self.net.add_monitor(self.m_inh, name="m_inh")
        if self.assoc is not None:
            self.m_assoc = Monitor(self.assoc, state_vars=("s",), time=None)
            self.net.add_monitor(self.m_assoc, name="m_assoc")
        else:
            self.m_assoc = None

    def get_spikes(self, gc_spikes_TxN: np.ndarray, ctx_spikes_TxK: np.ndarray, sim_time: int):
        T = int(sim_time)
        assert gc_spikes_TxN.shape[0] == T, "gc spikes T mismatch"
        assert ctx_spikes_TxK.shape[0] == T, "ctx spikes T mismatch"
        assert gc_spikes_TxN.shape[1] == self.N_in, "gc spikes N mismatch"
        assert ctx_spikes_TxK.shape[1] == self.CTX, "ctx spikes CTX mismatch"

        self.net.reset_state_variables()
        self.m_exc.reset_state_variables()
        self.m_inh.reset_state_variables()
        if self.m_assoc is not None:
            self.m_assoc.reset_state_variables()

        in_gc = torch.as_tensor(gc_spikes_TxN, dtype=torch.float32)
        in_ctx = torch.as_tensor(ctx_spikes_TxK, dtype=torch.float32)
        inputs = {"inp_gc": in_gc, "inp_ctx": in_ctx}
        self.net.run(inputs=inputs, time=T, input_time_dim=0, one_step=False)

        s_exc = self.m_exc.get("s").to(torch.float32)
        s_inh = self.m_inh.get("s").to(torch.float32)
        if self.assoc is not None and self.m_assoc is not None:
            s_assoc = self.m_assoc.get("s").to(torch.float32)
        else:
            # zero-width tensor so concatenation still works
            s_assoc = torch.zeros(T, 0, dtype=torch.float32)

        return s_exc, s_inh, s_assoc


# ----------------------------- main pipeline -----------------------------
def run(parameters: dict):
    # ---------------- seed / run mode ----------------
    seed = int(parameters.get("seed", 0))
    fresh_init = bool(parameters.get("fresh_init", True))
    run_context_analysis = bool(parameters.get("run_context_analysis", False))

    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    print(f"[SEED] {seed}")
    # Unpack params
    ANIMATE_TRAINING = parameters.get('animate_training', True)
    SAVE_FILE_ARG = parameters.get('save_file', None)
    LOAD_FILE_ARG = parameters.get('load_from_file', None)
    SCALES = parameters['scales']
    ROTATIONS = parameters['rotations']
    NUM_MODULES = parameters['num_modules']
    OFFSETS_PER_MOD = parameters['offsets_per_module']
    GLOBAL_SCALE = parameters['global_scale']
    SHARPNESSES = parameters['sharpness']
    SIM_TIME = parameters['sim_time']
    EXC_SIZE = parameters['exc_size']
    INH_SIZE = parameters['inh_size']
    ASSOC_SIZE = int(parameters.get('assoc_size', 0))  # associate pop (0 = disabled)
    OUT_SIZE = parameters['out_size']
    HYPERPARAMS = parameters['hyperparams']
    SPARSITIES = parameters['sparsities']
    RANGES = parameters['ranges']
    ALPHA = parameters['alpha']
    GAMMA = parameters['gamma']
    DECAY = parameters['decay']
    LR = parameters['lr']
    TRACE_LENGTH = parameters['trace_length']
    ENV_PATH = parameters['env_path']
    MAX_STEPS = int(parameters['max_steps'])
    # NEW: separate step cap for eval-only NEW tasks in continue-learning mode
    MAX_STEPS_EVAL_CONT_NEW = int(parameters.get(
        'max_steps_eval_continue_new', MAX_STEPS))

    NUM_EPISODES = parameters['episodes']
    VIDEO_DIR = parameters.get('video_dir', 'saves/anim')
    TASKS = parameters.get('tasks', [((11, 5), (0, 2))])  # (y,x) pairs
    NUM_ACTIONS = parameters.get('num_actions', 4)
    EXC_OUT_INIT_MODE = str(parameters.get('exc_out_init_mode', 'random')).lower()

    # panel mode for rasters
    PANEL_MODE = str(parameters.get('panel_mode', 'both')).lower()
    SHOW_RES_PANEL = PANEL_MODE in ('both', 'reservoir', 'res', 'res_only')
    SHOW_MOTOR_PANEL = PANEL_MODE in ('both', 'motor', 'motor_only')

    # Exploration controls
    WARMUP_EPS = int(parameters.get('warmup_eps', 10))
    WARMUP_DECAY = float(parameters.get('warmup_decay', 0.999))  # per-EPISODE
    TRAIN_DECAY = float(parameters.get('train_decay', 0.997))
    TRAIN_EPS_FLOOR = float(parameters.get('train_eps_floor', 0.05))
    TERMINAL_CONS = bool(parameters.get('terminal_consolidation', True))

    # Weight scan
    WEIGHTS_DELTA_EPS = float(parameters.get('weights_delta_eps', 1e-12))
    LOG_WEIGHT_SRC_CHG = bool(parameters.get('log_weight_source_changes', True))
    FORCE_WEIGHT_LABEL = parameters.get('force_weight_source_label', None)
    DEBUG_SCAN_START = bool(parameters.get('debug_weight_scan_on_start', True))

    # shaping OFF
    global MANHATTAN_BETA
    MANHATTAN_BETA = float(parameters.get('manhattan_beta', 0.0))

    # path incentives
    STEP_PENALTY = float(parameters.get('step_penalty', -0.20))
    LOOP_PENALTY = float(parameters.get('loop_penalty', -0.20))
    LOOP_WINDOW = int(parameters.get('loop_window', 10))
    GOAL_REWARD_BONUS = float(parameters.get('goal_reward_bonus', 1.0))
    IDLE_PENALTY = float(parameters.get('idle_penalty', -0.10))
    BACKTRACK_PENALTY = float(parameters.get('backtrack_penalty', -0.20))
    VISIT_PENALTY_BASE = float(parameters.get('visit_penalty_base', -0.02))

    # Eval behavior flags (kept for completeness)
    continue_learning_in_eval = bool(parameters.get('continue_learning_in_eval', True))

    # Eval-only controls
    skip_training = bool(parameters.get('skip_training', False))
    eval_tasks = parameters.get('eval_tasks', [])
    eval_episodes = int(parameters.get('eval_episodes', 1))
    load_weights_for_eval = parameters.get('load_weights_for_eval', None)
    save_weights_after_eval = bool(parameters.get('save_weights_after_eval', False))
    eval_video_dir = parameters.get('eval_video_dir', VIDEO_DIR)

    # ---------- Build unique PATH IDs from (start, goal) across train+eval ----------
    all_pairs = []
    for pair in TASKS:
        if pair not in all_pairs:
            all_pairs.append(pair)
    for pair in eval_tasks:
        if pair not in all_pairs:
            all_pairs.append(pair)

    PATH_LIST = []
    PATH2ID = {}
    for (start_xy, goal_xy) in all_pairs:
        key = (tuple(start_xy), tuple(goal_xy))
        if key not in PATH2ID:
            pid = len(PATH_LIST)
            PATH2ID[key] = pid
            PATH_LIST.append(key)

    N_PATHS = len(PATH_LIST)
    print(f"[PATHS] Found {N_PATHS} distinct (start, goal) paths.")

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(eval_video_dir, exist_ok=True)
    os.makedirs(os.path.join("saves", "qtables"), exist_ok=True)
    os.makedirs(os.path.join("saves", "weights"), exist_ok=True)

    # SINGLE GLOBAL WEIGHTS FILE (shared across all paths)
    GLOBAL_WEIGHTS_PATH = os.path.join(
        "saves", "weights", "weights_reservoir_to_out_GLOBAL.npy")
    # GLOBAL Q-table path
    GLOBAL_QTABLE_PATH = os.path.join("saves", "qtables", "Qtable_global.pkl")

    RES_CACHE = LOAD_FILE_ARG if LOAD_FILE_ARG else None
    SAVE_FILE = SAVE_FILE_ARG if SAVE_FILE_ARG else None

    # ----------------- Maze / lattice size (strict WIDTH=8, HEIGHT=12) -----------------
    WIDTH, HEIGHT = 8, 12
    base_env = DanaMaze(width=WIDTH, height=HEIGHT, trace_length=TRACE_LENGTH)

    # ---------- Build reservoir+GC spikes (lattice) with PATH-context (+ optional ASSOC) ----------
    def _build_lattice():
        print(f"[CACHE] Building reservoir + biological spikes (PATH-CTX + ASSOC) in memory: "
              f"EXC={EXC_SIZE}, INH={INH_SIZE}, ASSOC={ASSOC_SIZE}, CTX={N_PATHS}, T={SIM_TIME} ...")
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD,
                               GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)

        gc_activity = np.zeros((HEIGHT, WIDTH, gc_pop.n_cells), dtype=np.float32)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                gc_activity[y, x] = gc_pop.activity((x, y))

        def spike_train_generator(gc_act: np.ndarray, sim_time: int, max_firing_rates):
            time_denominator = 1000
            H, W, N = gc_act.shape
            spike_trains = np.zeros((H, W, sim_time, N), dtype=np.float32)
            for y in range(H):
                for x in range(W):
                    for k in range(N):
                        activity = gc_act[y, x, k]
                        max_freq = max_firing_rates[k]
                        spike_rate = activity * max_freq / time_denominator
                        if spike_rate > 0:
                            step = max(1, int(1.0 / float(spike_rate)))
                            spike_trains[y, x, ::step, k] = 1.0
            return spike_trains

        gc_spikes_yx_tk = spike_train_generator(
            gc_activity, sim_time=SIM_TIME, max_firing_rates=gc_pop.max_firing_rates)

        def gen(in_size, out_size, sparsity, w_range, negate=False):
            _wmin, wmax = w_range
            w = np.zeros(in_size * out_size, dtype=np.float32)
            n = int(max(0.0, sparsity) * in_size * out_size)
            if n > 0:
                w[:n] = 1.0
                np.random.shuffle(w)
                w *= float(wmax)
            w = w.reshape(in_size, out_size).astype(np.float32)
            return (-w if negate else w)

        N_in = gc_pop.n_cells
        # GC → exc/inh
        w_in_exc = gen(N_in, EXC_SIZE, SPARSITIES['in_exc'], RANGES['in_exc'])
        w_in_inh = gen(N_in, INH_SIZE, SPARSITIES['in_inh'], RANGES['in_inh'])
        # PATH-context → exc/inh  (size = N_PATHS)
        w_ctx_exc = gen(N_PATHS, EXC_SIZE,
                        min(1.0, max(0.02, SPARSITIES.get('ctx_exc', 0.05))),
                        (0, max(0.5, RANGES['in_exc'][1]*0.5)))
        w_ctx_inh = gen(N_PATHS, INH_SIZE,
                        min(1.0, max(0.0, SPARSITIES.get('ctx_inh', 0.0))),
                        (0, max(0.2, RANGES['in_inh'][1]*0.5)))
        # recurrent exc/inh
        w_exc_exc = gen(EXC_SIZE, EXC_SIZE, SPARSITIES['exc_exc'], RANGES['exc_exc'])
        w_exc_inh = gen(EXC_SIZE, INH_SIZE, SPARSITIES['exc_inh'], RANGES['exc_inh'])
        w_inh_exc = gen(INH_SIZE, EXC_SIZE,
                        SPARSITIES['inh_exc'], RANGES['inh_exc'], negate=True)
        w_inh_inh = gen(INH_SIZE, INH_SIZE,
                        SPARSITIES['inh_inh'], RANGES['inh_inh'], negate=True)
        # OPTIONAL: exc/inh → assoc (here ASSOC_SIZE=0 so these are unused)
        if ASSOC_SIZE > 0:
            w_exc_assoc = gen(EXC_SIZE, ASSOC_SIZE,
                              SPARSITIES.get('exc_assoc', 0.05),
                              RANGES.get('exc_assoc', RANGES['exc_exc']))
            w_inh_assoc = gen(INH_SIZE, ASSOC_SIZE,
                              SPARSITIES.get('inh_assoc', 0.0),
                              RANGES.get('inh_assoc', RANGES['inh_inh']),
                              negate=True)
        else:
            w_exc_assoc = None
            w_inh_assoc = None

        reservoir = ContextReservoir(
            N_in=N_in,
            EXC_SIZE=EXC_SIZE,
            INH_SIZE=INH_SIZE,
            ASSOC_SIZE=ASSOC_SIZE,
            CTX_SIZE=N_PATHS,
            w_in_exc=w_in_exc,
            w_in_inh=w_in_inh,
            w_exc_exc=w_exc_exc,
            w_exc_inh=w_exc_inh,
            w_inh_exc=w_inh_exc,
            w_inh_inh=w_inh_inh,
            w_ctx_exc=w_ctx_exc,
            w_ctx_inh=w_ctx_inh,
            w_exc_assoc=w_exc_assoc,
            w_inh_assoc=w_inh_assoc,
            hyper_params=HYPERPARAMS,
        )

        C_res = EXC_SIZE + INH_SIZE + ASSOC_SIZE
        # PATH dimension first: [path_id, y, x, t, channels]
        res_spikes_p_yx_t_c = torch.zeros(
            N_PATHS, HEIGHT, WIDTH, SIM_TIME, C_res, dtype=torch.float32)

        base_ctx = np.zeros((SIM_TIME, N_PATHS), dtype=np.float32)

        def ctx_pattern_for(P: int):
            ctx = base_ctx.copy()
            step = 20
            ctx[::step, P] = 1.0
            return ctx

        for P in range(N_PATHS):
            ctx_TxK = ctx_pattern_for(P)
            for y in range(HEIGHT):
                for x in range(WIDTH):
                    gc_TxN = gc_spikes_yx_tk[y, x]
                    exc_TxE, inh_TxI, assoc_TxA = reservoir.get_spikes(
                        gc_TxN, ctx_TxK, sim_time=SIM_TIME)
                    # squeeze batch dim if present
                    if exc_TxE.ndim == 3 and exc_TxE.size(1) == 1:
                        exc_TxE = exc_TxE.squeeze(1)
                    if inh_TxI.ndim == 3 and inh_TxI.size(1) == 1:
                        inh_TxI = inh_TxI.squeeze(1)
                    if assoc_TxA.ndim == 3 and assoc_TxA.size(1) == 1:
                        assoc_TxA = assoc_TxA.squeeze(1)
                    res_spikes_p_yx_t_c[P, y, x] = torch.cat(
                        (exc_TxE, inh_TxI, assoc_TxA), dim=-1)

        return res_spikes_p_yx_t_c

    res_spikes_lattice = None
    if RES_CACHE is not None:
        cache_path = os.path.join("saves", str(RES_CACHE))
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    res_spikes_lattice = pkl.load(f)
                ok = (tuple(res_spikes_lattice.shape[:4]) == (
                    N_PATHS, HEIGHT, WIDTH, SIM_TIME))
                if ok:
                    print(
                        f"[CACHE] Loaded OK: {cache_path} (shape={tuple(res_spikes_lattice.shape)})")
                else:
                    print("[CACHE] Mismatch vs expected → rebuilding in memory.")
                    res_spikes_lattice = None
            except Exception as e:
                print(f"[CACHE] Load failed ({e}) → rebuilding in memory.")
                res_spikes_lattice = None

    if res_spikes_lattice is None:
        res_spikes_lattice = _build_lattice()
        if SAVE_FILE is not None:
            try:
                cache_save_path = os.path.join("saves", str(SAVE_FILE))
                with open(cache_save_path, "wb") as f:
                    pkl.dump(res_spikes_lattice, f)
                print(f"[CACHE] Saved: {cache_save_path}")
            except OSError as e:
                print(f"[CACHE] Save skipped (disk error: {e}). Running from memory.")

    # readout init (reservoir → out)
    in_size_readout = EXC_SIZE + INH_SIZE + ASSOC_SIZE  # ASSOC_SIZE=0 here → exc+inh only
    if EXC_OUT_INIT_MODE == 'zeros':
        w_exc_out_init = np.zeros((in_size_readout, OUT_SIZE), dtype=np.float32)
    else:
        def gen_out(in_size, out_size, sparsity, w_range):
            _wmin, wmax = w_range
            w = np.zeros(in_size * out_size, dtype=np.float32)
            n = int(max(0.0, sparsity) * in_size * out_size)
            if n > 0:
                w[:n] = 1.0
                np.random.shuffle(w)
                w *= float(wmax)
            return w.reshape(in_size, out_size).astype(np.float32)
        w_exc_out_init = gen_out(in_size_readout, OUT_SIZE,
                                 SPARSITIES['exc_out'], RANGES['exc_out'])

    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE), dtype=np.float32)
    model = STDP_Q_Learning(
        in_size=in_size_readout,
        out_size=OUT_SIZE,
        w_exc_out=w_exc_out_init,
        w_out_out=w_out_out,
        exploration=1,
        alpha=ALPHA,
        gamma=GAMMA,
        num_actions=NUM_ACTIONS,
        wmin=RANGES['exc_out'][0],
        wmax=RANGES['exc_out'][1],
        decay=DECAY,
        lr=LR,
        hyper_params=HYPERPARAMS,
    )
    if not hasattr(model, "num_actions"):
        model.num_actions = NUM_ACTIONS
    if not hasattr(model, "out_size"):
        model.out_size = OUT_SIZE

    get_live_W_dyn = build_weight_resolver(
        model, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_source_changes=LOG_WEIGHT_SRC_CHG,
        force_label=FORCE_WEIGHT_LABEL,
        debug_scan_on_start=DEBUG_SCAN_START
    )

    def build_fig():
        fig = plt.figure(figsize=(12, 6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3, 4)
        res_spikes_ax = fig.add_subplot(gs[1, 0])
        motor_spikes_ax = fig.add_subplot(gs[2, 0])
        maze_ax = fig.add_subplot(gs[0:3, 2:4])
        for ax in (res_spikes_ax, motor_spikes_ax, maze_ax):
            apply_transparent(ax)
        return fig, res_spikes_ax, motor_spikes_ax, maze_ax

    # --- MUST exist for nonlocal binding (unconditional) ---
    fig = None
    res_spikes_ax = None
    motor_spikes_ax = None
    maze_ax = None

    if ANIMATE_TRAINING:
        fig, res_spikes_ax, motor_spikes_ax, maze_ax = build_fig()

    def build_env():
        print(f"[LATTICE] WIDTH(x)={WIDTH}  HEIGHT(y)={HEIGHT}")
        return Grid_Cell_Maze_Environment(
            width=WIDTH,
            height=HEIGHT,
            in_spikes=None,
            trace_length=TRACE_LENGTH,
            load_from=ENV_PATH,
        )

    def _apply_goal_to_env(env_obj, goal_yx):
        ok = False
        if hasattr(env_obj, "set_goal"):
            try:
                env_obj.set_goal(goal_yx)
                ok = True
            except Exception:
                pass
        if not ok:
            try:
                setattr(env_obj, "goal", goal_yx)
                ok = True
            except Exception:
                pass
        return ok
        # ---------- GLOBAL Q-table saver & loader ----------
    def save_global_q_table(path):
        if not hasattr(model, "q_table") or model.q_table is None:
            print("[Q-SAVE-GLOBAL] No q_table on model; skipping.")
            return False
        qdict = dict(model.q_table)
        with open(path, "wb") as f:
            pkl.dump(qdict, f)
        print(f"[Q-SAVE-GLOBAL] Saved global Q-table with {len(qdict)} states -> {path}")
        return True

    def load_global_q_table(path):
        if not os.path.exists(path):
            print(f"[Q-LOAD-GLOBAL] No global Q-table found at {path}; starting fresh.")
            return False
        try:
            with open(path, "rb") as f:
                qdict = pkl.load(f)
        except Exception as e:
            print(f"[Q-LOAD-GLOBAL] Failed to load ({e}); starting fresh.")
            return False
        model.q_table = defaultdict(zeros4)
        for k, v in qdict.items():
            model.q_table[k] = np.asarray(v, dtype=float)
        print(f"[Q-LOAD-GLOBAL] Loaded global Q-table with {len(model.q_table)} states from {path}")
        return True

    # ---------- synaptic weights save/load (GLOBAL) ----------
    def save_synaptic_weights(path):
        W, Tflag, lbl = get_live_W_dyn()
        if W is None:
            target = None
            lbl = None
            Tflag = False
            if hasattr(model, "weights") and hasattr(model.weights, "value"):
                target = model.weights.value
                lbl = "model.weights.value (fallback)"
            elif hasattr(model, "w_exc_out"):
                target = model.w_exc_out
                lbl = "model.w_exc_out (fallback)"
            if target is None:
                print("[SAVE] No weight matrix found to save.")
                return False
            W = _safe_to_numpy(target)

        Wn = np.asarray((W.T if Tflag else W), dtype=np.float32)

        tmp = path + ".tmp"
        np.save(tmp, Wn)

        if not path.endswith(".npy"):
            path = path + ".npy"
        if not tmp.endswith(".npy"):
            tmp = tmp + ".npy"

        os.replace(tmp, path)
        print(f"[SAVE] Synaptic weights -> {path} (from {lbl}, transpose={Tflag})")
        return True

    def load_synaptic_weights_into_model(path):
        if not os.path.exists(path):
            print(f"[LOAD] Missing weights: {path}")
            return False

        # ---- robust load ----
        try:
            if os.path.getsize(path) < 128:
                raise EOFError("weights file too small / empty")
            Wload = np.load(path)
            if not isinstance(Wload, np.ndarray) or Wload.size == 0:
                raise EOFError("weights file loaded empty")
        except Exception as e:
            bad = path + f".CORRUPT_{int(time.time())}"
            try:
                os.rename(path, bad)
                print(f"[LOAD] Corrupt/empty weights file -> renamed to {bad}")
            except Exception:
                print(f"[LOAD] Corrupt/empty weights file (could not rename): {e}")
            return False

        # ---- write into live model ----
        W, Tflag, _lbl = get_live_W_dyn()
        if W is None:
            print("[LOAD] No live weight tensor to write into.")
            return False

        target = None
        if hasattr(model, "weights") and hasattr(model.weights, "value"):
            target = model.weights.value
        elif hasattr(model, "w_exc_out"):
            target = model.w_exc_out

        if target is None:
            print("[LOAD] No writable target tensor found on model.")
            return False

        if not isinstance(target, torch.Tensor):
            print("[LOAD] Unexpected target type.")
            return False

        tensor = torch.from_numpy(
            Wload.T.astype(np.float32) if Tflag else Wload.astype(np.float32)
        )
        if tuple(target.shape) != tuple(tensor.shape):
            print(f"[LOAD] shape mismatch (need {tuple(target.shape)}, got {tuple(tensor.shape)})")
            return False

        target.data.copy_(tensor)
        print(f"[LOAD] Restored synaptic weights from {path} into live model.")
        return True



    # ---------- one episode ----------
    def run_episode(env_local, start_yx, goal_yx, P: int,
                    animate=False, warmup=False,
                    eps_start=0.2, decay=0.995, eps_floor=0.05, writer=None,
                    maze_only=False, learning_mode="train",
                    max_steps_local=None):
        """
        P here is PATH_ID, not quadrant.
        max_steps_local: if None → use global MAX_STEPS; otherwise use this cap.
        """
        nonlocal fig, res_spikes_ax, motor_spikes_ax, maze_ax
        if animate and fig is None:
            fig, res_spikes_ax, motor_spikes_ax, maze_ax = build_fig()

        try:
            state0, coords_yx, _ = env_local.reset(
                start_coords=start_yx, goal_coords=goal_yx)
        except TypeError:
            state0, coords_yx = env_local.reset(start_coords=start_yx), start_yx

        print(f"[EP-START P={P}] mode={learning_mode} eps_start={eps_start:.4f} "
              f"floor={eps_floor} decay={decay} warmup={warmup}")
        steps = 0
        out_spikes = None
        recent_positions = deque(maxlen=max(1, LOOP_WINDOW))
        recent_positions.append(tuple(coords_yx))
        prev_coords = tuple(coords_yx)
        visit_counts = defaultdict(int)
        visit_counts[tuple(coords_yx)] += 1

        if max_steps_local is None:
            max_steps_local = MAX_STEPS

        def state_from(coords):
            y, x = int(coords[0]), int(coords[1])
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                raise IndexError(
                    f"coords out of bounds (y,x)=({y},{x}) for WIDTH={WIDTH}, HEIGHT={HEIGHT}")
            return res_spikes_lattice[P, y, x]

        def _grab_frame(step_no, path_pts):
            if animate and writer is not None and fig is not None:
                _solidify_bg_for_gif(
                    fig, (res_spikes_ax, motor_spikes_ax, maze_ax), maze_ax, writer)
                fig.canvas.draw()
                writer.grab_frame()

        state_t = state_from(coords_yx)
        if animate:
            if maze_ax is not None:
                maze_ax.clear()
                apply_transparent(maze_ax)
            if not maze_only:
                if res_spikes_ax is not None and SHOW_RES_PANEL:
                    res_spikes_ax.clear()
                    apply_transparent(res_spikes_ax)
                    draw_raster(res_spikes_ax, state_t,
                                SIM_TIME, "Reservoir (PATH-CTX)")
                if motor_spikes_ax is not None and SHOW_MOTOR_PANEL:
                    motor_spikes_ax.clear()
                    apply_transparent(motor_spikes_ax)
                    draw_empty_raster(motor_spikes_ax, "Motor Spikes")
            try:
                env_local.plot(coords_yx, q_table=None, ax=maze_ax, state_behavior=None)
                set_xy_index_ticks(maze_ax, WIDTH, HEIGHT)
                sy, sx = start_yx
                gy, gx = goal_yx
                maze_ax.scatter([sx], [sy], s=110, marker="o", c=RED,
                                edgecolors="black", linewidths=0.8, zorder=6)
                maze_ax.scatter([gx], [gy], s=130, marker="o", c=GREEN,
                                edgecolors="black", linewidths=0.8, zorder=7)
                maze_ax.text(0.02, 0.98, "step=0", transform=maze_ax.transAxes,
                             va="top", ha="left", fontsize=10, color=BLACK,
                             bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.6))
            except Exception:
                env_local.plot(coords_yx, q_table=None, ax=maze_ax, state_behavior=None)
                set_xy_index_ticks(maze_ax, WIDTH, HEIGHT)
            _grab_frame(0, [coords_yx])

        eps = float(eps_start)
        path_pts = [tuple(coords_yx)]

        for t in count():
            explore = (np.random.rand() < eps)
            # No fake motor spikes: must use real output spikes from the model
            action, out_spikes = model.select_action(state_t, SIM_TIME, explore)

            new_state_t, reward, terminated, new_coords_yx = env_local.step(action)
            steps += 1

            if learning_mode in ("train", "eval_continue", "warmup", "eval_frozen"):
                reward += STEP_PENALTY
                if tuple(new_coords_yx) == tuple(coords_yx):
                    reward += IDLE_PENALTY
                if tuple(new_coords_yx) == prev_coords:
                    reward += BACKTRACK_PENALTY
                if LOOP_WINDOW > 0 and tuple(new_coords_yx) in recent_positions:
                    reward += LOOP_PENALTY
                v = visit_counts.get(tuple(new_coords_yx), 0)
                if v > 0:
                    reward += VISIT_PENALTY_BASE * (v ** 0.5)
                if terminated or (new_coords_yx == goal_yx):
                    reward += GOAL_REWARD_BONUS

            if MANHATTAN_BETA > 0.0 and hasattr(env_local, "goal"):
                gy, gx = goal_yx
                y, x = coords_yx
                ny, nx = new_coords_yx
                d0 = abs(y-gy)+abs(x-gx)
                d1 = abs(ny-gy)+abs(nx-gx)
                reward += MANHATTAN_BETA*(d0-d1)

            # GOAL-dependent Q-state (P is ignored inside make_q_state)  # <<< CHANGED
            s = make_q_state(coords_yx,     goal_yx, P)
            s_next = make_q_state(new_coords_yx, goal_yx, P)
            if steps == 1:
                print("[DEBUG] first s =", s)
                print("[DEBUG] first s_next =", s_next)

            if steps == 1:
                print("[DEBUG] first s =", s, " first s_next =", s_next, "type(s)=", type(s))

            if learning_mode == "warmup":
                # Q-learning only, no STDP
                delta_Q = model.Q_Learning(s, action, reward, s_next)
                if steps % 50 == 0:
                    print("[DEBUG] mode=warmup steps=", steps,
                        "len(q_table)=", len(model.q_table))
            elif learning_mode in ("train", "eval_continue"):
                # Q-learning + STDP-RL
                delta_Q = model.Q_Learning(s, action, reward, s_next)
                if steps % 50 == 0:
                    print("[DEBUG] mode=", learning_mode, "steps=", steps, "len(q_table)=", len(model.q_table))
                    if len(model.q_table) > 0:
                        print("[DEBUG] sample key:", next(iter(model.q_table)))
                st_in = state_t if isinstance(state_t, torch.Tensor) else torch.as_tensor(
                    state_t, dtype=torch.float32)
                out_in = out_spikes if isinstance(out_spikes, torch.Tensor) else torch.as_tensor(
                    out_spikes, dtype=torch.float32)
                model.STDP_RL(int(np.sign(delta_Q)), st_in, out_in, action)
                model.reset_state_variables()
                eps = max(eps_floor, eps * decay)

            elif learning_mode == "eval_frozen":
                # No learning; just run policy
                pass

            if animate:
                if maze_ax is not None:
                    maze_ax.clear()
                    apply_transparent(maze_ax)
                if not maze_only:
                    if res_spikes_ax is not None and SHOW_RES_PANEL:
                        res_spikes_ax.clear()
                        apply_transparent(res_spikes_ax)
                        draw_raster(res_spikes_ax, state_t,
                                    SIM_TIME, "Reservoir (PATH-CTX)")
                    if motor_spikes_ax is not None and SHOW_MOTOR_PANEL:
                        motor_spikes_ax.clear()
                        apply_transparent(motor_spikes_ax)
                        draw_motor_raster(motor_spikes_ax, out_spikes,
                                          SIM_TIME, "Motor Spikes", num_actions=NUM_ACTIONS)
                try:
                    env_local.plot(new_coords_yx, q_table=None,
                                   ax=maze_ax, state_behavior=None)
                    set_xy_index_ticks(maze_ax, WIDTH, HEIGHT)
                    sy, sx = start_yx
                    gy, gx = goal_yx
                    maze_ax.scatter([sx], [sy], s=110, marker="o", c=RED,
                                    edgecolors="black", linewidths=0.8, zorder=6)
                    maze_ax.scatter([gx], [gy], s=130, marker="o", c=GREEN,
                                    edgecolors="black", linewidths=0.8, zorder=7)
                    path_pts.append(tuple(new_coords_yx))
                    if len(path_pts) >= 2:
                        px = [p[1] for p in path_pts]
                        py = [p[0] for p in path_pts]
                        maze_ax.plot(px, py, linewidth=1.5,
                                     color=BLUE, alpha=0.9, zorder=5)
                    maze_ax.text(0.02, 0.98, f"step={steps}", transform=maze_ax.transAxes,
                                 va="top", ha="left", fontsize=10, color=BLACK,
                                 bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.6))
                except Exception:
                    env_local.plot(new_coords_yx, q_table=None,
                                   ax=maze_ax, state_behavior=None)
                    set_xy_index_ticks(maze_ax, WIDTH, HEIGHT)
                _grab_frame(steps, path_pts)

            reached_goal = (terminated or (new_coords_yx == goal_yx))
            recent_positions.append(tuple(new_coords_yx))
            visit_counts[tuple(new_coords_yx)] += 1
            prev_coords = tuple(coords_yx)

            if reached_goal or steps >= max_steps_local:
                if TERMINAL_CONS and reached_goal and learning_mode in ("train", "eval_continue"):
                    try:
                        st_in = state_t if isinstance(state_t, torch.Tensor) else torch.as_tensor(
                            state_t, dtype=torch.float32)
                        out_in = out_spikes if isinstance(out_spikes, torch.Tensor) else torch.as_tensor(
                            out_spikes, dtype=torch.float32)
                        model.STDP_RL(+1, st_in, out_in, action)
                        model.reset_state_variables()
                        print("[TERMINAL] consolidation tick (+)")
                    except Exception as _e_term:
                        print(f"[TERMINAL] consolidation warn: {_e_term}")
                print(
                    f"[EP-END] steps={steps} success={bool(reached_goal)} mode={learning_mode} P={P}")
                return steps, bool(reached_goal), float(eps)

            state_t, coords_yx = state_from(new_coords_yx), new_coords_yx

    # ---------- blocks ----------
    def run_block(task_start, task_goal, episodes, animate_last, base_name, learning_mode,
                  eps_start, decay, eps_floor, maze_only, P: int,
                  max_steps_local=None):
        env_local = build_env()
        _apply_goal_to_env(env_local, task_goal)
        eps_carry = float(eps_start)

        for ep in range(episodes):
            is_last = (ep == episodes-1) and animate_last
            if is_last:
                base = os.path.join(
                    VIDEO_DIR if "TRAIN" in base_name else eval_video_dir, f"{base_name}_LAST")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation-{learning_mode.upper()}-LAST] Saving to: {out_path}")
                with writer.saving(plt.gcf(), out_path, dpi=120):
                    _steps, _ok, eps_out = run_episode(
                        env_local, start_yx=task_start, goal_yx=task_goal, P=P,
                        animate=True, warmup=(learning_mode == "warmup"),
                        eps_start=eps_carry if learning_mode != "warmup" else eps_start,
                        decay=decay, eps_floor=eps_floor,
                        writer=writer, maze_only=maze_only, learning_mode=learning_mode,
                        max_steps_local=max_steps_local
                    )
            else:
                _steps, _ok, eps_out = run_episode(
                    env_local, start_yx=task_start, goal_yx=task_goal, P=P,
                    animate=False, warmup=(learning_mode == "warmup"),
                    eps_start=eps_carry if learning_mode != "warmup" else eps_start,
                    decay=decay, eps_floor=eps_floor,
                    writer=None, maze_only=maze_only, learning_mode=learning_mode,
                    max_steps_local=max_steps_local
                )

            if learning_mode == "warmup":
                eps_carry = max(eps_floor, float(eps_start) * (WARMUP_DECAY ** (ep+1)))
            elif learning_mode in ("train", "eval_continue"):
                eps_carry = float(eps_out)
            elif learning_mode == "eval_frozen":
                eps_carry = float(eps_start)

            print(f"[Task s{task_start[0]},{task_start[1]}->g{task_goal[0]},{task_goal[1]} P={P}] "
                  f"Episode {ep+1}/{episodes} done.")

        return eps_carry

    # ================== EVALUATION (for robustness) ==================
    def evaluate_all_tasks_fixed(tasks_to_eval, max_steps_local=None):
        all_steps = []
        all_success = []

        for (start_xy, goal_xy) in tasks_to_eval:
            key = (tuple(start_xy), tuple(goal_xy))
            P = PATH2ID[key]

            env_local = build_env()
            _apply_goal_to_env(env_local, goal_xy)

            steps, ok, _ = run_episode(
                env_local,
                start_yx=start_xy,
                goal_yx=goal_xy,
                P=P,
                animate=False,
                warmup=False,
                eps_start=0.0,   # greedy
                decay=1.0,
                eps_floor=0.0,
                writer=None,
                maze_only=True,
                learning_mode="eval_frozen",
                max_steps_local=max_steps_local if max_steps_local is not None else MAX_STEPS,
            )

            all_steps.append(float(steps))
            all_success.append(float(ok))

        return {
            "success_rate": float(np.mean(all_success)),
            "mean_steps": float(np.mean(all_steps)),
            "std_steps": float(np.std(all_steps)),
            "num_success": int(np.sum(all_success)),
            "n_tasks": len(tasks_to_eval),
        }



    def _train_eval_for_task(start_xy, goal_xy, P: int):
        print(
            f"\n=== Training for start (y,x) {start_xy} -> goal {goal_xy}  [P(path_id)={P}] ===")
        sy, sx = start_xy
        gy, gx = goal_xy

        # One GLOBAL q_table across all goals/paths (keys are goal-based)  # <<< CHANGED (comment only)
        if not hasattr(model, "q_table") or model.q_table is None:
            model.q_table = defaultdict(zeros4)

        if WARMUP_EPS > 0:
            print(
                f"[WARMUP] {WARMUP_EPS} episodes (Q-only; eps const in-episode; decays between episodes)")
            _ = run_block(start_xy, goal_xy, WARMUP_EPS, animate_last=False,
                          base_name=f"task_P{P}_s{start_xy[0]}_{start_xy[1]}__g{goal_xy[0]}_{goal_xy[1]}_WARMUP",
                          learning_mode="warmup", eps_start=1.0, decay=0.999,
                          eps_floor=0.05, maze_only=False, P=P,
                          max_steps_local=None)  # uses MAX_STEPS

        eps_carry_train = run_block(start_xy, goal_xy, NUM_EPISODES, animate_last=ANIMATE_TRAINING,
                                    base_name=f"task_P{P}_s{start_xy[0]}_{start_xy[1]}__g{goal_xy[0]}_{goal_xy[1]}_TRAIN",
                                    learning_mode="train", eps_start=1.0, decay=TRAIN_DECAY,
                                    eps_floor=TRAIN_EPS_FLOOR, maze_only=False, P=P,
                                    max_steps_local=None)  # uses MAX_STEPS
        print(
            f"[TRAIN] carried epsilon into eval: eps_carry_train={eps_carry_train:.4f} P={P}")

        # Save & reload GLOBAL synaptic weights (shared for all PATHs)
        save_synaptic_weights(GLOBAL_WEIGHTS_PATH)
        _ = load_synaptic_weights_into_model(GLOBAL_WEIGHTS_PATH)

        print("\n================= EVAL RUN (continue-learning) =================")
        eps0, dec, floor = float(eps_carry_train), TRAIN_DECAY, TRAIN_EPS_FLOOR
        _ = run_block(start_xy, goal_xy, episodes=1, animate_last=True,
                      base_name=f"task_P{P}_s{sy}_{sx}__g{gy}_{gx}_EVAL",
                      learning_mode="eval_continue", eps_start=eps0, decay=dec,
                      eps_floor=floor, maze_only=True, P=P,
                      max_steps_local=None)  # uses MAX_STEPS

    # ---------- TRAINING (by PATH ID, shared GLOBAL weights) ----------
    print("\n================= TRAINING (by path ID, GLOBAL weights) =================")

    # For robustness runs, start fresh for each seed unless explicitly continuing
    if not fresh_init:
        _ = load_synaptic_weights_into_model(GLOBAL_WEIGHTS_PATH)

    # Initialize or reset global Q-table before training
    model.q_table = defaultdict(zeros4)

    for (start_xy, goal_xy) in TASKS:
        key = (tuple(start_xy), tuple(goal_xy))
        P = PATH2ID[key]
        _train_eval_for_task(start_xy, goal_xy, P=P)

    # Save global Q-table (all goals, all states) after training  # <<< comment only
    _ = save_global_q_table(GLOBAL_QTABLE_PATH)

    # ---------- eval-only on new tasks (continue-learning, using GLOBAL Q + GLOBAL weights) ----------
    if eval_tasks:
        print("\n================= EVAL-ONLY ON NEW TASKS (continue-learning) =================")
        # Load weights and Q-table snapshot from disk
        _ = load_synaptic_weights_into_model(GLOBAL_WEIGHTS_PATH)
        _ = load_global_q_table(GLOBAL_QTABLE_PATH)

        eps0, dec, floor = 0.2, TRAIN_DECAY, TRAIN_EPS_FLOOR
        for (start_xy, goal_xy) in eval_tasks:
            key = (tuple(start_xy), tuple(goal_xy))
            if key not in PATH2ID:
                print(f"[WARN] Eval task {key} not in PATH2ID; using P=0 as fallback.")
                P = 0
            else:
                P = PATH2ID[key]

            print(
                f"\n=== Eval-only (continue-learning) for NEW start {start_xy} -> goal {goal_xy}  [P(path_id)={P}] ===")
            sy, sx = start_xy
            gy, gx = goal_xy

            # Load GLOBAL weights for eval (shared across all paths)
            loaded_ok = load_synaptic_weights_into_model(GLOBAL_WEIGHTS_PATH)

            if not loaded_ok and load_weights_for_eval is not None:
                _ = load_synaptic_weights_into_model(load_weights_for_eval)

            # IMPORTANT: do NOT reset model.q_table here → eval continues from learned Q

            _ = run_block(start_xy, goal_xy, episodes=eval_episodes, animate_last=True,
                          base_name=f"task_P{P}_s{start_xy[0]}_{start_xy[1]}__g{goal_xy[0]}_{goal_xy[1]}_EVALONLY",
                          learning_mode="eval_continue", eps_start=eps0, decay=dec,
                          eps_floor=floor, maze_only=True, P=P,
                          max_steps_local=MAX_STEPS_EVAL_CONT_NEW)

            if save_weights_after_eval:
                # Optionally overwrite GLOBAL weights snapshot after eval
                save_synaptic_weights(GLOBAL_WEIGHTS_PATH)

    # ------------------ AUTO RUN CONTEXT ANALYSIS (A) ------------------
    # Uses your canonical pair: same start (2,0), different goals (0,2) vs (2,3)
    # Saves figures under: saves/context_analysis/
    # ------------------ AUTO RUN CONTEXT ANALYSIS (A) ------------------
    if run_context_analysis:
        try:
            ok = run_context_effect_analysis(
                res_spikes_lattice=res_spikes_lattice,
                PATH2ID=PATH2ID,
                TASKS=TASKS,
                SIM_TIME=SIM_TIME,
                EXC_SIZE=EXC_SIZE,
                out_dir="saves/context_analysis",
                cell_yx=(2, 0),
                pairA=((2, 0), (0, 2)),
                pairB=((2, 0), (2, 3)),
            )
            if not ok:
                run_context_effect_analysis(
                    res_spikes_lattice=res_spikes_lattice,
                    PATH2ID=PATH2ID,
                    TASKS=TASKS,
                    SIM_TIME=SIM_TIME,
                    EXC_SIZE=EXC_SIZE,
                    out_dir="saves/context_analysis",
                    cell_yx=None,
                    pairA=None,
                    pairB=None,
                )
        except Exception as e:
            print(f"[CTX-ANALYSIS] failed: {e}")

        # -------- POSTHOC OVERLAY ALL 16 PATHS (same cell) --------
        try:
            for K in [20, 30, 50, 100]:
                run_overlay_all_paths_posthoc(
                    res_spikes_lattice=res_spikes_lattice,
                    PATH_LIST=PATH_LIST,
                    SIM_TIME=SIM_TIME,
                    EXC_SIZE=EXC_SIZE,
                    out_dir=f"saves/context_analysis/cell_3_2_K{K}",
                    cell_yx=(3, 2),
                    topk=K,
                    raster_marker_size=20.0,
                    raster_alpha=0.70,
                    raster_marker="s",
                )
        except Exception as e:
            print(f"[ALLPATH-POSTHOC] failed: {e}")
        # ---------------------------------------------------------

    final_eval = evaluate_all_tasks_fixed(TASKS, max_steps_local=MAX_STEPS)
    results_dir = os.path.join("saves", "robustness")
    os.makedirs(results_dir, exist_ok=True)

    seed_summary = {
        "seed": seed,
        "success_rate": final_eval["success_rate"],
        "mean_steps": final_eval["mean_steps"],
        "std_steps": final_eval["std_steps"],
        "num_success": final_eval["num_success"],
        "n_tasks": final_eval["n_tasks"],
    }

    with open(os.path.join(results_dir, f"seed_{seed:03d}_summary.pkl"), "wb") as f:
        pkl.dump(seed_summary, f)

    print(f"[ROBUSTNESS][seed={seed}] "
          f"success_rate={seed_summary['success_rate']:.4f} "
          f"mean_steps={seed_summary['mean_steps']:.2f} "
          f"std_steps={seed_summary['std_steps']:.2f}")

    print("[DONE]")
   
    return seed_summary


if __name__ == '__main__':
    primes = np.array([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53])
    
    params = {
        'animate_training': True,
        'save_file': None,
        'load_from_file': None,
        'num_modules': 5,
        'offsets_per_module': 3,
        'scales': primes,
        'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi],
        'sharpness': 1.25,
        'sim_time': 1200,
        'exc_size': 2000,
        'inh_size': 1,
        'assoc_size': 0,   # NO associate population
        'out_size': 400,
        'hyperparams': {
            "exc_refrac": 1, "exc_reset": -64, "exc_tc_decay": 20, "exc_tc_decay_out": 20,
            "exc_tc_theta_decay": 10_000, "exc_theta_plus": 0, "exc_thresh": -49,
            "inh_refrac": 1, "inh_reset": -64, "inh_tc_decay": 10_000,
            "inh_tc_theta_decay": 10_000, "inh_theta_plus": 0, "inh_thresh": -60,
            "refrac_out": 0, "reset_out": -64, "tc_decay_out": 20,
            "tc_theta_decay_out": 10_000, "theta_plus_out": 0, "thresh_out": -49,
        },
        'ranges': {
            'in_exc': (0, 6.5),
            'in_inh': (0, 1),
            'exc_exc': (0, 1),
            'exc_inh': (0, 1),
            'inh_exc': (-1, 0),
            'inh_inh': (-1, 0),
            'exc_out': (0, 1),
            'out_out': (-1, -1),
        },
        'sparsities': {
            'in_exc': 0.12,
            'in_inh': 0.0,
            'exc_exc': 0.0,
            'exc_inh': 0.0,
            'inh_exc': 0.0,
            'inh_inh': 0.0,
            'exc_out': 0.25,
            'out_out': 0.0,
        },
        'alpha': 0.01,
        'gamma': 0.90,
        'decay': 0.5,
        'lr': 0.1,
        'trace_length': 0,
        'env_path': None,
        'max_steps': 800,                 # train / per-task eval
        'max_steps_eval_continue_new': 30,  # NEW: cap for eval-only NEW tasks
        'episodes': 25,
        'tasks': [((2,  0), (0, 2)),((2,  0), (2, 3)),
                  ((0,  5), (2, 7)),((0,  2), (2, 7)),
                  ((2,  7), (2, 4)),((2,  7), (5, 5)),
                  ((9,  0), (11, 2)),((9,  0), (9, 3)),
                  ((11,  2), (6, 2)),((9,  7), (11, 5)),
                  ((9,  7), (6, 5)),((11,  5), (6, 5)),
                  ((9,  7), (9, 4)), ((6,  2), (9, 7)),
                  ((2,  0), (9, 7)),((9,  0), (7, 5)),
                  ((2,  7), (9, 0)),((0,  5), (11, 2)),
                  ((0,  2), (11, 5))],
        'video_dir': "saves/anim",
        'num_actions': 4,
        'force_weight_source_label': None,
        'weights_delta_eps': 1e-12,
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,
        'manhattan_beta': 0.0,
        'step_penalty': -0.20,
        'loop_penalty': -0.20,
        'loop_window': 10,
        'goal_reward_bonus': 1.0,
        'idle_penalty': -0.10,
        'backtrack_penalty': -0.20,
        'visit_penalty_base': -0.02,
        'warmup_eps': 100,
        'warmup_decay': 0.999,
        'train_decay': 0.997,
        'train_eps_floor': 0.05,
        'terminal_consolidation': True,
        'exc_out_init_mode': 'random',
        'continue_learning_in_eval': True,
        'skip_training': False,
        'eval_tasks': [((2,  0), (0, 2)),((2,  0), (2, 3)),
                  ((0,  5), (2, 7)),((0,  2), (2, 7)),
                  ((2,  7), (2, 4)),((2,  7), (5, 5)),
                  ((9,  0), (11, 2)),((9,  0), (9, 3)),
                  ((11,  2), (6, 2)),((9,  7), (11, 5)),
                  ((9,  7), (6, 5)),((11,  5), (6, 5)),
                  ((9,  7), (9, 4)), ((6,  2), (9, 7)),
                  ((2,  0), (9, 7)),((9,  0), (7, 5)),
                  ((2,  7), (9, 0)),((0,  5), (11, 2)),
                  ((0,  2), (11, 5))],
        'eval_episodes': 1,
        'load_weights_for_eval': None,
        'save_weights_after_eval': False,
        'eval_video_dir': "saves/anim_evalonly",
        'panel_mode': 'both',  # 'both', 'reservoir', 'motor', 'res_only', 'motor_only'
        'fresh_init': True,
        'run_context_analysis': False,
        'animate_training': False,
    }
    seeds = list(range(10))   # later you can change to 20 or 50
    all_results = []

    robustness_dir = os.path.join("saves", "robustness")
    os.makedirs(robustness_dir, exist_ok=True)

    for seed in seeds:
        print("\n" + "=" * 60)
        print(f"RUNNING SEED {seed}")
        print("=" * 60)

        params_this = dict(params)
        params_this["seed"] = seed

        result = run(params_this)
        all_results.append(result)

    success_rates = np.array([r["success_rate"] for r in all_results], dtype=float)
    mean_steps = np.array([r["mean_steps"] for r in all_results], dtype=float)
    std_steps = np.array([r["std_steps"] for r in all_results], dtype=float)

    grand_summary = {
        "seeds": seeds,
        "n_seeds": len(seeds),
        "mean_success_rate": float(np.mean(success_rates)),
        "std_success_rate": float(np.std(success_rates)),
        "mean_of_mean_steps": float(np.mean(mean_steps)),
        "std_of_mean_steps": float(np.std(mean_steps)),
        "mean_of_std_steps": float(np.mean(std_steps)),
        "all_results": all_results,
    }

    with open(os.path.join(robustness_dir, "maze2_multiseed_summary.pkl"), "wb") as f:
        pkl.dump(grand_summary, f)

    csv_path = os.path.join(robustness_dir, "maze2_multiseed_summary.csv")
    with open(csv_path, "w") as f:
        f.write("seed,success_rate,mean_steps,std_steps,num_success,n_tasks\n")
        for r in all_results:
            f.write(f"{r['seed']},{r['success_rate']},{r['mean_steps']},"
                    f"{r['std_steps']},{r['num_success']},{r['n_tasks']}\n")

    print("\n" + "=" * 60)
    print("[MULTI-SEED SUMMARY]")
    print(f"n_seeds = {grand_summary['n_seeds']}")
    print(f"success_rate = {grand_summary['mean_success_rate']:.4f} ± {grand_summary['std_success_rate']:.4f}")
    print(f"mean_steps   = {grand_summary['mean_of_mean_steps']:.2f} ± {grand_summary['std_of_mean_steps']:.2f}")
    print("=" * 60)

