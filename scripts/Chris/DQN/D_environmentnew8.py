# D_environmentnew8.py — pinned weights panel + diverging colormap + deep auditor + hard clamp
# Panels:
#   - Weights: heatmap (NO TITLE) + orange overlay showing changed cells (pinned to model.weights.value)
#   - Reservoir: raster (throttled drawing for speed)
#   - Motor: raster (old autoscale X)
#   - Maze: unchanged (env.plot)
#
# Debug:
#   - Deep startup scan listing arrays/tensors inside the model
#   - Auto/forced selection of live trainable matrix (2D or flattened 1D)
#   - Per-step checksum on the selected matrix
#   - Global deep auditor over every array (proves whether *anything* changes)
#   - Hard clamp after each STDP step to keep weights bounded (configurable)

from collections import defaultdict
from itertools import count
import os, sys, types, pickle as pkl
import importlib.util as _iu

# ---------------- Matplotlib (headless) ----------------
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import animation as _anim
from matplotlib.animation import FFMpegWriter, PillowWriter

# -------- Optional ALE stub so bindsnet env import doesn't pull gym / gymnasium --------
if _iu.find_spec("ale_py") is None:
    sys.modules.setdefault("ale_py", types.ModuleType("ale_py"))

import numpy as np
import torch

from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning
from D_environmentnew2_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

def zeros4(): return np.zeros(4, dtype=float)

# -------------------- GC & spikes helpers --------------------
def grid_cell_activity_generator(maze_size, gc_pop: GC_Population):
    x_range, y_range = maze_size
    activity = np.zeros((x_range, y_range, gc_pop.n_cells))
    for i in range(x_range):
        for j in range(y_range):
            activity[i, j] = gc_pop.activity((i, j))
    return activity

def spike_train_generator(gc_activity: np.array, sim_time, max_firing_rates):
    time_denominator = 1000  # ms
    x_range, y_range, n_cells = gc_activity.shape
    spike_trains = np.zeros((*gc_activity.shape, sim_time))
    for i in range(x_range):
        for j in range(y_range):
            for k in range(n_cells):
                activity = gc_activity[i, j, k]
                max_freq = max_firing_rates[k]
                spike_rate = activity * max_freq / time_denominator
                if spike_rate > 0:
                    step = max(1, int(1.0 / spike_rate))
                    spike_trains[i, j, k, ::step] = 1
    return spike_trains

def generate_grid_out_weights(in_size, out_size, sparsity, w_range):
    _wmin, wmax = w_range
    w = np.zeros(in_size * out_size)
    n = int(sparsity * in_size * out_size)
    if n > 0:
        w[:n] = 1
        np.random.shuffle(w)
        w *= wmax
    return w.reshape(in_size, out_size)

def generate_res_out_weights(in_size, out_size, sparsity, w_range):
    _wmin, wmax = w_range
    w = np.zeros(in_size * out_size)
    n = int(sparsity * in_size * out_size)
    if n > 0:
        w[:n] = 1
        np.random.shuffle(w)
        w *= wmax
    return w.reshape(in_size, out_size)

# ---------------- Visualization helpers ----------------
BLUE = "#1976d2"
ORANGE = "#ff5722"

def _to_numpy(arr):
    try:
        if torch.is_tensor(arr):
            return arr.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(arr)

def _to_time_neuron(spikes_2d, sim_time):
    S = _to_numpy(spikes_2d)
    if S.ndim == 1:
        N = S.shape[0]; T = int(sim_time)
        out = np.zeros((T, N), dtype=float)
        out[-1] = (S > 0).astype(float)
        return out
    if S.ndim != 2:
        S = S.reshape(S.shape[0], -1)
    T, N = S.shape
    if T != sim_time and N == sim_time:
        S = S.T
    return S

def apply_transparent(ax):
    ax.set_facecolor((1, 1, 1, 0))
    for s in ax.spines.values():
        s.set_alpha(0.3)

def draw_gc_raster_on_axes(ax, gc_spike_trains, x, y, sim_time, title=None):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]
    r, c = np.nonzero(spikes > 0)
    ax.clear(); apply_transparent(ax)
    ax.scatter(c, r, s=1, c=BLUE, marker="s")
    ax.invert_yaxis(); ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("GC idx")
    ax.set_title(title or f"GC @ (x={x}, y={y})")

def draw_reservoir_raster(ax, spikes_2d, sim_time, title, stride_t=4, row_stride=4):
    Sfull = _to_time_neuron(spikes_2d, sim_time)
    S = Sfull[::max(1, int(stride_t)), ::max(1, int(row_stride))]
    tx, ny = np.nonzero(S.T > 0)
    tx = tx * max(1, int(stride_t))
    ny = ny * max(1, int(row_stride))
    ax.clear(); apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis(); ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def draw_motor_raster_on_axes_old(ax, spikes_2d, sim_time, title):
    S = _to_time_neuron(spikes_2d, sim_time)
    tx, ny = np.nonzero(S.T > 0)
    ax.clear(); apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def draw_empty_raster(ax, title):
    ax.clear(); apply_transparent(ax)
    ax.set_title(title); ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")

def _fabricate_out_spikes(T: int, out_size: int, num_actions: int, action: int, width: int = 20) -> torch.Tensor:
    group = max(1, out_size // num_actions)
    a0, a1 = action * group, min(out_size, (action + 1) * group)
    fake = torch.zeros(T, out_size)
    fake[max(0, T - width):, a0:a1] = 1
    return fake

def _infer_out_spikes_from_state(state, get_live_W_dyn, sim_time, thr=0.0):
    try:
        W, Tflag, _ = get_live_W_dyn()
        if W is None: return None
        if Tflag: W = W.T
        W = np.asarray(W)
        S = _to_time_neuron(state, sim_time)
        if S.shape[1] != W.shape[0]: return None
        Y = S.dot(W)
        return torch.tensor((Y > thr).astype(float), dtype=torch.float32)
    except Exception:
        return None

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

# -------------------- Deep scanner over model --------------------
def _densify(x):
    try:
        if torch.is_tensor(x) and getattr(x, "layout", None) is not None and str(x.layout).endswith("sparse"):
            return x.to_dense()
    except Exception:
        pass
    return x

def _safe_to_numpy(x):
    x = _densify(x)
    if torch.is_tensor(x):
        x = x.detach().cpu()
        try: return x.numpy()
        except Exception: return np.array(x.tolist(), dtype=np.float64)
    if isinstance(x, np.ndarray): return x
    try: return np.asarray(x)
    except Exception: return None

def _iter_children(obj):
    if isinstance(obj, dict):
        for k, v in list(obj.items()):
            yield ("item", k, v)
        return
    if isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield ("index", i, v)
        return
    try:
        for name, val in vars(obj).items():
            yield ("attr", name, val)
    except Exception:
        pass

def _iter_arrays_recursive(root, max_depth=5):
    stack = [(root, [("root", "<model>")], 0)]
    seen = set()
    while stack:
        obj, path_tokens, depth = stack.pop()
        oid = id(obj)
        if oid in seen: continue
        seen.add(oid)

        arr = None
        if torch.is_tensor(obj) or isinstance(obj, np.ndarray):
            arr = _safe_to_numpy(obj)
        if arr is not None:
            label = _format_path(path_tokens)
            yield (label, list(path_tokens), arr)
            continue

        if depth >= max_depth:
            continue

        try:
            w = getattr(obj, "w", None)
            if w is not None:
                arrw = _safe_to_numpy(w)
                if arrw is not None:
                    pt = path_tokens + [("attr", "w")]
                    yield (_format_path(pt), list(pt), arrw)
        except Exception:
            pass

        for kind, key, child in _iter_children(obj):
            pt = path_tokens + [(kind, key)]
            stack.append((child, pt, depth + 1))

def _format_path(tokens):
    out = []
    for kind, key in tokens:
        if kind == "root": out.append(str(key))
        elif kind == "attr": out.append(f".{key}")
        elif kind == "item": out.append(f"[{repr(key)}]")
        elif kind == "index": out.append(f"[{key}]")
        else: out.append(f".{key}")
    return "".join(out).replace("<model>", "model")

def _fetch_by_tokens(root, tokens):
    cur = root
    for kind, key in tokens[1:]:  # skip ("root", "<model>")
        if kind == "attr":
            cur = getattr(cur, key)
        elif kind in ("item", "index"):
            cur = cur[key]
        else:
            cur = getattr(cur, key)
    return cur

# -------------------- Weight resolver (deep) --------------------
def build_weight_resolver(model, in_size, out_size, delta_eps=1e-12,
                          log_source_changes=True, force_label=None,
                          debug_scan_on_start=True, avoid_substrings=("mask",), max_depth=5):
    """
    get_live_W_dyn() -> (W2D, transpose_flag, label)
    - Deeply searches model for arrays/tensors.
    - Accepts shape (in,out) or (out,in) or flat len(in*out).
    - Avoids labels containing avoid_substrings on first pass.
    """
    def _normalize_to_matrix(Wraw):
        W = _safe_to_numpy(Wraw)
        if W is None: return None, False
        if W.ndim == 2:
            if W.shape == (in_size, out_size): return W, False
            if W.shape == (out_size, in_size): return W.T, True
            return None, False
        if W.ndim == 1 and W.size == in_size * out_size:
            return W.reshape(in_size, out_size), False
        return None, False

    candidates = []
    if debug_scan_on_start:
        print("\n[weights-scan] Deep listing of array/tensor candidates:")
    for label, tokens, arr in _iter_arrays_recursive(model, max_depth=max_depth):
        W2, Tflag = _normalize_to_matrix(arr)
        if W2 is not None:
            candidates.append((label, tokens))
        if debug_scan_on_start:
            shape = tuple(np.shape(arr))
            print(f"  - {label:<60} shape={shape}")

    if not candidates:
        print("[weights-scan] No (in,out)/(out,in)/flat candidates found.")
    else:
        uniq = sorted(set(lbl for lbl, _ in candidates))
        print(f"[weights-scan] Found {len(uniq)} unique matrix-like candidates.")

    state = {"prev": {}, "selected": None}

    def _fetch_matrix_by_label(lbl):
        for label, tokens in candidates:
            if label == lbl:
                raw = _fetch_by_tokens(model, tokens)
                W2, Tf = _normalize_to_matrix(raw)
                if W2 is None:
                    raise ValueError(f"Label {lbl} present but incompatible shape now.")
                return W2, Tf
        raise KeyError(f"Label {lbl} not found among matrix-like candidates.")

    def get_live_W_dyn():
        if force_label:
            try:
                Wf, Tf = _fetch_matrix_by_label(force_label)
                if state["selected"] is None or state["selected"][0] != force_label:
                    state["selected"] = (force_label, Tf)
                    if log_source_changes:
                        print(f"WEIGHT SRC (forced) -> {force_label} (transpose={Tf})")
                state["prev"][force_label] = np.array(Wf, copy=True)
                return Wf, Tf, force_label
            except Exception as e:
                print(f"WARNING: forced weight label failed: {e}")

        for pass_idx in (0, 1):
            best = None; best_delta = -1.0
            for label, tokens in candidates:
                if pass_idx == 0 and any(s in label.lower() for s in avoid_substrings):
                    continue
                try:
                    raw = _fetch_by_tokens(model, tokens)
                    W2, Tf = _normalize_to_matrix(raw)
                    if W2 is None: continue
                    prev = state["prev"].get(label)
                    if prev is None or prev.shape != W2.shape:
                        delta = np.inf
                    else:
                        delta = float(np.sum(np.abs(W2 - prev) > float(delta_eps)))
                    state["prev"][label] = np.array(W2, copy=True)
                    if delta > best_delta:
                        best = (label, W2, Tf); best_delta = delta
                except Exception:
                    continue
            if best is not None:
                lbl, W2, Tf = best
                if state["selected"] is None or state["selected"][0] != lbl:
                    state["selected"] = (lbl, Tf)
                    if log_source_changes:
                        print(f"WEIGHT SRC -> {lbl} (transpose={Tf})")
                return W2, Tf, lbl

        return None, False, None

    return get_live_W_dyn

# -------------------- Persistent weights artist --------------------
class WeightsArtist:
    def __init__(self, ax):
        self.ax = ax
        apply_transparent(ax)
        # Diverging colormap centered at 0 so negatives show
        self.im = ax.imshow(np.zeros((2, 2)), interpolation='nearest',
                            aspect='auto', origin='upper',
                            cmap='coolwarm', vmin=-1.0, vmax=1.0, animated=True)
        self.overlay = ax.scatter([], [], s=1.0, c=ORANGE, marker="s", alpha=0.9, animated=True)
        self.prev = None
        ax.set_xlabel("Out idx"); ax.set_ylabel("In idx")

    def update(self, W, delta_eps=1e-12, max_change_points=200000):
        W = np.asarray(W)
        if W.ndim != 2: W = W.reshape(W.shape[0], -1)
        vmax = max(float(np.max(np.abs(W))), 1e-15)
        self.im.set_data(W)
        self.im.set_clim(-vmax, +vmax)  # symmetric around zero for signed weights
        rr = cc = np.array([], dtype=int)
        if self.prev is not None and self.prev.shape == W.shape:
            changed_mask = np.abs(W - self.prev) > float(delta_eps)
            rr, cc = np.nonzero(changed_mask)
            if rr.size > max_change_points:
                idx = np.random.choice(rr.size, max_change_points, replace=False)
                rr, cc = rr[idx], cc[idx]
        if rr.size:
            self.overlay.set_offsets(np.column_stack((cc, rr)))
        else:
            self.overlay.set_offsets(np.empty((0, 2)))
        self.prev = W.copy()

# -------------------- Global deep auditor --------------------
def build_deep_auditor(model, delta_eps=1e-12, max_depth=5):
    last = {}  # path -> array copy

    def audit(tag="", top_k=12, print_all=False):
        print(f"\n[WEIGHT-AUDIT {tag}]")
        rows = []
        for label, tokens, arr in _iter_arrays_recursive(model, max_depth=max_depth):
            A = _safe_to_numpy(arr)
            if A is None: continue
            A = A.astype(np.float64, copy=False)
            prev = last.get(label)
            if prev is not None and prev.shape == A.shape:
                changed = int(np.count_nonzero(np.abs(A - prev) > float(delta_eps)))
                sD = float(A.sum() - prev.sum())
                l2D = float(np.sqrt((A**2).sum()) - np.sqrt((prev**2).sum()))
            else:
                changed, sD, l2D = -1, np.nan, np.nan
            rows.append((label, tuple(A.shape), changed, sD, l2D,
                         float(A.min()), float(A.max()), float(A.mean())))
            last[label] = A.copy()

        rows.sort(key=lambda r: (r[2] if r[2] > 0 else 0), reverse=True)
        to_print = rows if print_all else [r for r in rows if r[2] and r[2] > 0][:top_k]
        if not to_print:
            print("  (no changes detected across candidates)")
        else:
            for (label, shape, changed, sD, l2D, mn, mx, mu) in to_print:
                print(f"  - {label:<60} shape={shape} changed={changed:>7} "
                      f"sumΔ={sD:+.3e} l2Δ={l2D:+.3e} min={mn:.3e} max={mx:.3e} mean={mu:.3e}")

    return audit

# -------------------- Clamp helper (new) --------------------
def _clamp_model_attr(model, dotted: str, lo: float, hi: float):
    """
    Clamp a tensor/ndarray attribute reachable via a dotted path from `model`.
    Example: dotted="weights.value" clamps `model.weights.value`.
    """
    obj = model
    for name in dotted.split("."):
        obj = getattr(obj, name)
    if torch.is_tensor(obj):
        with torch.no_grad():
            obj.data.clamp_(lo, hi)
    else:
        A = _safe_to_numpy(obj)
        if A is not None:
            np.clip(A, lo, hi, out=A)

# -------------------- Plasticity probe (optional) --------------------
def plasticity_probe(model, get_live_W_dyn, sim_time, in_size, out_size):
    try:
        W0, Tf, lbl = get_live_W_dyn()
        if W0 is None:
            print("[probe] No live weight matrix found.")
            return
        if Tf: W0 = W0.T
        W0c = np.array(W0, copy=True)

        T = int(sim_time)
        pre = torch.zeros(T, in_size); post = torch.zeros(T, out_size)
        pre[max(0, T - 10):, :min(16, in_size)] = 1
        post[max(0, T - 10):, :min(16, out_size)] = 1

        model.STDP_RL(+1, pre, post, action=0)
        model.reset_state_variables()

        W1, Tf2, _ = get_live_W_dyn()
        if W1 is None: print("[probe] matrix disappeared"); return
        if Tf2: W1 = W1.T
        D = np.asarray(W1) - W0c
        print(f"[probe] {lbl} changed elems: {int((np.abs(D) > 1e-12).sum())}  sumΔ={D.sum():+.3e}")
    except Exception as e:
        print("[probe] STDP probe error:", e)

# -------------------- STDP gating policy --------------------
def compute_stdp_gate(delta_Q, reward, mode: str) -> int:
    mode = (mode or "deltaQ").lower()
    if mode == "positive": return +1
    if mode == "reward":   return 1 if reward > 0 else (-1 if reward < 0 else 0)
    if mode == "none":     return 0
    return int(np.sign(delta_Q))

# ------------------------------ Main pipeline ---------------------------------
def run(parameters: dict):
    # Unpack
    PLOT              = parameters['plot']
    ANIMATE_TRAINING  = parameters['animate_training']
    SAVE_FILE         = parameters['save_file']
    LOAD_FROM_FILE    = parameters['load_from_file']
    SCALES            = parameters['scales']
    ROTATIONS         = parameters['rotations']
    NUM_MODULES       = parameters['num_modules']
    OFFSETS_PER_MOD   = parameters['offsets_per_module']
    GLOBAL_SCALE      = parameters['global_scale']
    SHARPNESSES       = parameters['sharpness']
    SIM_TIME          = parameters['sim_time']
    EXC_SIZE          = parameters['exc_size']
    INH_SIZE          = parameters['inh_size']
    OUT_SIZE          = parameters['out_size']
    HYPERPARAMS       = parameters['hyperparams']
    SPARSITIES        = parameters['sparsities']
    RANGES            = parameters['ranges']
    ALPHA             = parameters['alpha']
    GAMMA             = parameters['gamma']
    DECAY             = parameters['decay']
    LR                = parameters['lr']
    TRACE_LENGTH      = parameters['trace_length']
    ENV_PATH          = parameters['env_path']
    MAX_STEPS         = parameters['max_steps']
    NUM_EPISODES      = parameters['episodes']
    VIDEO_DIR         = parameters.get('video_dir', 'saves/anim')
    TASKS             = parameters.get('tasks', [((2, 0), (0, 2)), ((5, 2), (0, 2))])
    NUM_ACTIONS       = parameters.get('num_actions', 4)

    # Debug knobs
    EXC_OUT_INIT_MODE = str(parameters.get('exc_out_init_mode', 'random')).lower()
    LOG_WEIGHTS_EVERY = int(parameters.get('log_weights_every', 25))
    WEIGHTS_DELTA_EPS = float(parameters.get('weights_delta_eps', 1e-12))
    LOG_WEIGHT_SRC_CHG= bool(parameters.get('log_weight_source_changes', True))
    FORCE_WEIGHT_LABEL= parameters.get('force_weight_source_label', None)
    DEBUG_SCAN_START  = bool(parameters.get('debug_weight_scan_on_start', True))
    AUDIT_EVERY       = int(parameters.get('audit_every', LOG_WEIGHTS_EVERY if LOG_WEIGHTS_EVERY>0 else 25))
    AUDIT_FULL_ON_START = bool(parameters.get('audit_full_on_start', True))
    OUT_BURST_WIDTH   = int(parameters.get('out_burst_width', 20))
    STDP_GATE_MODE    = str(parameters.get('stdp_gate_mode', 'deltaQ'))
    RUN_PROBE         = bool(parameters.get('run_plasticity_probe', False))
    AVOID_LABELS      = tuple(parameters.get('avoid_weight_labels', ['mask']))
    ANIMATE_EVERY     = int(parameters.get('animate_every', 5))
    RES_STRIDE_T      = int(parameters.get('res_raster_stride_t', 4))
    RES_ROW_STRIDE    = int(parameters.get('res_raster_row_stride', 4))
    MAX_SCAN_DEPTH    = int(parameters.get('max_scan_depth', 6))

    # Clamp controls (NEW)
    ENABLE_CLAMP      = bool(parameters.get('enable_clamp', True))
    CLAMP_ATTR        = str(parameters.get('clamp_attr', 'weights.value'))  # path under model
    CLAMP_MIN         = float(parameters.get('clamp_min', -2.0))
    CLAMP_MAX         = float(parameters.get('clamp_max',  2.0))

    os.makedirs("saves", exist_ok=True); os.makedirs(VIDEO_DIR, exist_ok=True)

    # 1) Env size
    base_env = DanaMaze(width=12, height=8, trace_length=TRACE_LENGTH)
    MAZE_SIZE = (base_env.width, base_env.height)

    # 2) Build or load reservoir spikes
    want_load = LOAD_FROM_FILE is not None and os.path.exists(f"saves/{LOAD_FROM_FILE}")
    if not want_load:
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)
        gc_activity = grid_cell_activity_generator(MAZE_SIZE, gc_pop)
        gc_spike_trains = spike_train_generator(gc_activity, sim_time=SIM_TIME, max_firing_rates=gc_pop.max_firing_rates)

        n_cells = gc_pop.n_cells
        w_in_exc = generate_grid_out_weights(n_cells, EXC_SIZE, SPARSITIES['in_exc'], RANGES['in_exc'])
        w_in_inh = generate_grid_out_weights(n_cells, INH_SIZE, SPARSITIES['in_inh'], RANGES['in_inh'])
        w_exc_exc = generate_grid_out_weights(EXC_SIZE, EXC_SIZE, SPARSITIES['exc_exc'], RANGES['exc_exc'])
        w_exc_inh = generate_grid_out_weights(EXC_SIZE, INH_SIZE, SPARSITIES['exc_inh'], RANGES['exc_inh'])
        w_inh_exc = -generate_grid_out_weights(INH_SIZE, EXC_SIZE, SPARSITIES['inh_exc'], RANGES['inh_exc'])
        w_inh_inh = -generate_grid_out_weights(INH_SIZE, INH_SIZE, SPARSITIES['inh_inh'])

        reservoir = Reservoir(
            in_size=n_cells, exc_size=EXC_SIZE, inh_size=INH_SIZE,
            w_in_exc=w_in_exc, w_in_inh=w_in_inh,
            w_exc_exc=w_exc_exc, w_exc_inh=w_exc_inh,
            w_inh_exc=w_inh_exc, w_inh_inh=w_inh_inh,
            hyper_params=HYPERPARAMS,
        )

        SIM_T = SIM_TIME
        res_spike_trains = torch.zeros(MAZE_SIZE[0], MAZE_SIZE[1], SIM_T, EXC_SIZE + INH_SIZE)
        for x in range(MAZE_SIZE[0]):
            for y in range(MAZE_SIZE[1]):
                gc_xy = gc_spike_trains[x, y]
                if gc_xy.ndim != 2 or gc_xy.shape[0] != gc_pop.n_cells or gc_xy.shape[1] != SIM_T:
                    raise ValueError(f"GC spikes at ({x},{y}) have shape {gc_xy.shape}, expected ({gc_pop.n_cells}, {SIM_T})")
                inp = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(inp, sim_time=SIM_T)

                if exc_spikes.dim() == 3 and exc_spikes.size(1) == 1: exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim() == 3 and inh_spikes.size(1) == 1: inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim() == 3 and exc_spikes.size(0) == 1 and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.squeeze(0); inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0) != SIM_T and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.transpose(0, 1); inh_spikes = inh_spikes.transpose(0, 1)

                res_spike_trains[x, y] = torch.cat((exc_spikes.to(torch.float32), inh_spikes.to(torch.float32)), dim=-1)

        if SAVE_FILE:
            with open(f"saves/{SAVE_FILE}", "wb") as f: pkl.dump(res_spike_trains, f)
            with open("saves/grid_spikes.pkl", "wb") as f: pkl.dump(gc_spike_trains, f)
    else:
        with open(f"saves/{LOAD_FROM_FILE}", "rb") as f: res_spike_trains = pkl.load(f)
        with open("saves/grid_spikes.pkl", "rb") as f: gc_spike_trains = pkl.load(f)

    # 3) STDP + Q-learning model
    if EXC_OUT_INIT_MODE == 'zeros':
        w_exc_out_init = np.zeros((EXC_SIZE + INH_SIZE, OUT_SIZE), dtype=float)
    else:
        w_exc_out_init = generate_res_out_weights(EXC_SIZE + INH_SIZE, OUT_SIZE, SPARSITIES['exc_out'], RANGES['exc_out'])

    model = STDP_Q_Learning(
        in_size=EXC_SIZE + INH_SIZE, out_size=OUT_SIZE,
        w_exc_out=w_exc_out_init, w_out_out=np.zeros((OUT_SIZE, OUT_SIZE)),
        exploration=1, alpha=ALPHA, gamma=GAMMA, num_actions=NUM_ACTIONS,
        wmin=RANGES['exc_out'][0], wmax=RANGES['exc_out'][1],
        decay=DECAY, lr=LR, hyper_params=HYPERPARAMS,
    )
    if not hasattr(model, "num_actions"): model.num_actions = NUM_ACTIONS
    if not hasattr(model, "out_size"):    model.out_size   = OUT_SIZE

    # Build resolver & auditor (FORCED to the discovered matrix)
    get_live_W_dyn = build_weight_resolver(
        model, EXC_SIZE + INH_SIZE, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_source_changes=LOG_WEIGHT_SRC_CHG,
        force_label=parameters.get('force_weight_source_label'),
        debug_scan_on_start=DEBUG_SCAN_START,
        avoid_substrings=AVOID_LABELS,
        max_depth=MAX_SCAN_DEPTH,
    )
    audit_deep = build_deep_auditor(model, delta_eps=WEIGHTS_DELTA_EPS, max_depth=MAX_SCAN_DEPTH)

    if RUN_PROBE:
        plasticity_probe(model, get_live_W_dyn, SIM_TIME, EXC_SIZE + INH_SIZE, OUT_SIZE)

    # -------- Animation figure --------
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12, 6)); fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3, 4)
        weights_ax      = fig.add_subplot(gs[0, 0])
        res_spikes_ax   = fig.add_subplot(gs[1, 0])
        gc_spikes_ax    = fig.add_subplot(gs[1, 1])
        motor_spikes_ax = fig.add_subplot(gs[2, 0])
        maze_ax         = fig.add_subplot(gs[0:3, 2:4])
        for ax in (weights_ax, res_spikes_ax, gc_spikes_ax, motor_spikes_ax, maze_ax): apply_transparent(ax)
        weights_artist = WeightsArtist(weights_ax)
    else:
        fig = weights_ax = res_spikes_ax = motor_spikes_ax = gc_spikes_ax = maze_ax = None
        weights_artist = None

    # -------- build env per task --------
    def build_env():
        return Grid_Cell_Maze_Environment(
            width=MAZE_SIZE[0], height=MAZE_SIZE[1],
            in_spikes=res_spike_trains, trace_length=TRACE_LENGTH, load_from=ENV_PATH,
        )

    # -------------------- Episode runner -------------------
    def run_episode(env_local, start_coords, goal_xy, animate=False, warmup=False, eps_start=1.0, decay=0.999, writer=None):
        state, coords, _ = env_local.reset(start_coords=start_coords)
        history = []; eps = float(eps_start); out_spikes = None
        last_sum = last_l2 = None

        if not warmup and AUDIT_FULL_ON_START:
            audit_deep(tag=f"episode start baseline s={start_coords} g={goal_xy}", print_all=True)

        for t in count():
            do_draw = animate and (t % max(1, ANIMATE_EVERY) == 0)
            if do_draw and t >= 0:
                res_spikes_ax.clear(); motor_spikes_ax.clear(); gc_spikes_ax.clear(); maze_ax.clear()
                for ax_ in (res_spikes_ax, motor_spikes_ax, gc_spikes_ax, maze_ax): apply_transparent(ax_)

                Wcur, Tf, _ = get_live_W_dyn()
                if Wcur is not None:
                    if Tf: Wcur = Wcur.T
                    weights_artist.update(np.asarray(Wcur), delta_eps=WEIGHTS_DELTA_EPS)
                else:
                    weights_ax.text(0.5, 0.5, "Weights unavailable", ha="center", va="center", color=BLUE, transform=weights_ax.transAxes)

                draw_reservoir_raster(res_spikes_ax, state, SIM_TIME, "Reservoir Spikes",
                                      stride_t=RES_STRIDE_T, row_stride=RES_ROW_STRIDE)
                draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, coords[0], coords[1], SIM_TIME, title=f"GC @ {coords}")

                valid_series = False
                if out_spikes is not None:
                    S = _to_time_neuron(out_spikes, SIM_TIME)
                    if S.shape[0] == SIM_TIME:
                        valid_series = True
                        draw_motor_raster_on_axes_old(motor_spikes_ax, S, SIM_TIME, "Motor Spikes")
                if not valid_series:
                    inf = _infer_out_spikes_from_state(state, get_live_W_dyn, SIM_TIME, thr=0.0)
                    if inf is not None:
                        draw_motor_raster_on_axes_old(motor_spikes_ax, inf, SIM_TIME, "Motor Spikes (inferred)")
                    else:
                        draw_empty_raster(motor_spikes_ax, "Motor Spikes")

                env_local.plot(coords, q_table=None, ax=maze_ax, state_behavior=None)
                plt.tight_layout()
                if writer is not None:
                    fig.canvas.draw(); writer.grab_frame()
                else:
                    plt.pause(0.00001)

            # action selection
            explore = (np.random.rand() < eps)
            if not warmup:
                try:
                    action, out_spikes = model.select_action(state, SIM_TIME, explore)
                except Exception:
                    action = np.random.randint(NUM_ACTIONS) if explore else (
                        np.argmax(model.q_table[coords]) if coords in model.q_table else np.random.randint(NUM_ACTIONS)
                    )
                    out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action, width=OUT_BURST_WIDTH)
            else:
                action = np.random.randint(NUM_ACTIONS) if explore else (
                    np.argmax(model.q_table[coords]) if coords in model.q_table else np.random.randint(NUM_ACTIONS)
                )
                out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action, width=OUT_BURST_WIDTH)

            # env step + learning
            new_state, reward, terminated, new_coords = env_local.step(action)
            delta_Q = model.Q_Learning(coords, action, reward, new_coords)

            if not warmup:
                gate = compute_stdp_gate(delta_Q, reward, STDP_GATE_MODE)
                try:
                    model.STDP_RL(gate, state, out_spikes, action)
                finally:
                    model.reset_state_variables()

                # --- NEW: hard clamp live matrix to keep it bounded ---
                if ENABLE_CLAMP:
                    _clamp_model_attr(model, CLAMP_ATTR, CLAMP_MIN, CLAMP_MAX)

                if LOG_WEIGHTS_EVERY > 0 and (t % LOG_WEIGHTS_EVERY == 0):
                    Wcur, Tf, _ = get_live_W_dyn()
                    if Wcur is not None:
                        if Tf: Wcur = Wcur.T
                        Wcur = np.asarray(Wcur, dtype=np.float64)
                        s = float(Wcur.sum()); l2 = float(np.sqrt((Wcur**2).sum()))
                        if last_sum is not None and last_l2 is not None:
                            print("[weights] t={} sumΔ={:+.3e} l2Δ={:+.3e} min={:.3e} max={:.3e} mean={:.3e}".format(
                                t+1, s - last_sum, l2 - last_l2, float(Wcur.min()), float(Wcur.max()), float(Wcur.mean())
                            ))
                        else:
                            print("[weights] t={} sum={:.6e} l2={:.6e} min={:.3e} max={:.3e} mean={:.3e}".format(
                                t+1, s, l2, float(Wcur.min()), float(Wcur.max()), float(Wcur.mean())
                            ))
                        last_sum, last_l2 = s, l2

                if AUDIT_EVERY > 0 and (t % AUDIT_EVERY == 0):
                    audit_deep(tag=f"t={t+1} after STDP", top_k=12, print_all=False)

            eps *= decay
            history.append((coords, action, reward, new_coords, delta_Q))
            print("[t={:04d}] R={:.2f} dQ={:+d} explore={} eps={:.3f}".format(
                t+1, reward, int(np.sign(delta_Q)), explore, eps
            ))

            if terminated or t >= MAX_STEPS:
                print("Episode finished after {} timesteps".format(t+1))
                break

            state, coords = new_state, new_coords

        return history, eps

    # -------------------- Train per (start, goal) --------------------
    q_tables = {}

    def train_for_task(start, goal, warmup_eps=200, train_eps=NUM_EPISODES):
        env_local = build_env()
        print(f"\n=== Training Q-table for start {start} -> goal {goal} ===")
        q_tables[(start, goal)] = defaultdict(zeros4)
        model.q_table = q_tables[(start, goal)]

        for _ in range(warmup_eps):
            _history, _ = run_episode(env_local, start_coords=start, goal_xy=goal,
                                      animate=False, warmup=True, eps_start=1.0, decay=0.999)
        ep_lengths = []
        sx, sy = start; gx, gy = goal
        for ep in range(train_eps):
            if ANIMATE_TRAINING:
                base = os.path.join(VIDEO_DIR, f"task_s{sx}_{sy}__g{gx}_{gy}_ep_{ep+1:04d}")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation] Saving to: {out_path}")
                with writer.saving(plt.gcf(), out_path, dpi=120):
                    history, _ = run_episode(env_local, start_coords=start, goal_xy=goal,
                                             animate=True, warmup=False, eps_start=0.1, decay=0.999, writer=writer)
            else:
                history, _ = run_episode(env_local, start_coords=start, goal_xy=goal,
                                         animate=False, warmup=False, eps_start=0.1, decay=0.999, writer=None)
            ep_lengths.append(len(history))
            print(f"[Task s{sx},{sy}->g{gx},{gy}] Episode {ep+1}/{train_eps} - Steps: {len(history)}")

        with open(f"saves/qtable_start_{sx}_{sy}__goal_{gx}_{gy}.pkl", "wb") as f:
            pkl.dump(dict(q_tables[(start, goal)]), f)

        plt.figure()
        plt.plot(ep_lengths, label=f'start {start} -> goal {goal}', color=BLUE)
        plt.legend(); plt.title(f"Training Curve (steps) for start {start} -> goal {goal}")
        plt.savefig(f"saves/training_curve_s{sx}_{sy}__g{gx}_{gy}.png", dpi=200, transparent=True)
        plt.close()

    for (start_xy, goal_xy) in TASKS:
        train_for_task(start_xy, goal_xy, warmup_eps=200, train_eps=NUM_EPISODES)

# ------------------------------- Entry point -----------------------------------
if __name__ == '__main__':
    primes = np.array([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53])
    np.random.seed(2)
    params = {
        'plot': False,
        'animate_training': True,
        'save_file': "5000_res_dana.pkl",
        'load_from_file': "5000_res_dana.pkl",
        'num_modules': 5,
        'offsets_per_module': 3,
        'scales': primes,
        'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi],
        'sharpness': 1.25,
        'sim_time': 2000,  # ms
        'exc_size': 3000,
        'inh_size': 1,
        'out_size': 100 * 4,
        'hyperparams': {
            "exc_refrac": 1, "exc_reset": -64, "exc_tc_decay": 20,
            "exc_tc_theta_decay": 10_000, "exc_theta_plus": 0, "exc_thresh": -49,
            "inh_refrac": 1, "inh_reset": -64, "inh_tc_decay": 10_000,
            "inh_tc_theta_decay": 10_000, "inh_theta_plus": 0, "inh_thresh": -60,
            "refrac_out": 0, "reset_out": -64, "tc_decay_out": 20,
            "tc_theta_decay_out": 10_000, "theta_plus_out": 0, "thresh_out": -49,
        },
        'ranges': {
            'in_exc': (0, 6.5), 'in_inh': (0, 1),
            'exc_exc': (0, 1),  'exc_inh': (0, 1),
            'inh_exc': (-1, 0), 'inh_inh': (-1, 0),
            'exc_out': (0, 1),  'out_out': (-1, -1),
        },
        'sparsities': {
            'in_exc': 0.12, 'in_inh': 0.0,
            'exc_exc': 0.0, 'exc_inh': 0.0,
            'inh_exc': 0.0, 'inh_inh': 0.0,
            'exc_out': 0.2, 'out_out': 0.0,
        },
        'alpha': 0.01, 'gamma': 0.99, 'decay': 0.5,
        'lr': 0.001,                         # gentler learning rate (was 0.01)
        'trace_length': 0, 'env_path': None, 'max_steps': 1000,
        'episodes': 10,
        'video_dir': "saves/anim",
        'tasks': [((2, 0), (9, 7)), ((5, 2), (0, 2))],
        'num_actions': 4,

        # Debug & selection knobs
        'exc_out_init_mode': 'random',
        'log_weights_every': 25,
        'weights_delta_eps': 1e-6,          # less “all-on” overlay (was 1e-12)
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,

        # PIN THE PANEL TO THE REAL MATRIX YOU FOUND
        'force_weight_source_label': 'model.weights.value',

        'avoid_weight_labels': ['mask'],
        'max_scan_depth': 6,

        # Auditor controls
        'audit_every': 50,                   # quieter logs (was 25)
        'audit_full_on_start': True,

        # Plasticity & animation throttling
        'out_burst_width': 5,                # narrower output burst (was 20)
        'stdp_gate_mode': 'reward',          # steadier than ΔQ sign
        'run_plasticity_probe': False,
        'animate_every': 5,
        'res_raster_stride_t': 4,
        'res_raster_row_stride': 4,

        # Clamp controls (NEW)
        'enable_clamp': True,
        'clamp_attr': 'weights.value',       # under model.*
        'clamp_min': -2.0,
        'clamp_max':  2.0,
    }

    ALPHA = params['alpha']; GAMMA = params['gamma']; DECAY = params['decay']; LR = params['lr']
    TRACE_LENGTH = params['trace_length']; ENV_PATH = params['env_path']; MAX_STEPS = params['max_steps']
    run(params)
