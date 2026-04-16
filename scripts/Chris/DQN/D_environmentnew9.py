# D_environmentnew6_differentqanim.py  (restored working panel + robust weight scanner)
from collections import defaultdict, deque
from itertools import count
import os
import pickle as pkl
import math
import types

# Headless-friendly backend
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import animation as _anim
from matplotlib.animation import FFMpegWriter, PillowWriter

import numpy as np
import torch

from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning
from D_environmentnew2_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

def zeros4():
    return np.zeros(4, dtype=float)

# -------------------- Spike & GC helpers --------------------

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
                    step = max(1, int(1 / spike_rate))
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
        N = S.shape[0]
        T = int(sim_time)
        out = np.zeros((T, N), dtype=float)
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
    for spine in ax.spines.values():
        spine.set_alpha(0.3)

def draw_gc_raster_on_axes(ax, gc_spike_trains, x, y, sim_time, title=None):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]  # (n_cells, sim_time)
    r, c = np.nonzero(spikes > 0)
    ax.clear()
    apply_transparent(ax)
    ax.scatter(c, r, s=1, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GC idx")
    ax.set_title(title or "GC @ (x={}, y={})".format(x, y))

def draw_reservoir_raster(ax, spikes_2d, sim_time, title):
    S = _to_time_neuron(spikes_2d, sim_time)  # (T, N)
    tx, ny = np.nonzero(S.T > 0)
    ax.clear()
    apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def draw_motor_raster_on_axes_old(ax, spikes_2d, sim_time, title):
    S = _to_time_neuron(spikes_2d, sim_time)
    tx, ny = np.nonzero(S.T > 0)
    ax.clear()
    apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def draw_empty_raster(ax, title):
    ax.clear()
    apply_transparent(ax)
    ax.set_title(title)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Neuron idx")

def _fabricate_out_spikes(T: int, out_size: int, num_actions: int, action: int) -> torch.Tensor:
    group = max(1, out_size // num_actions)
    a0, a1 = action * group, min(out_size, (action + 1) * group)
    fake = torch.zeros(T, out_size)
    fake[-1, a0:a1] = 1
    return fake

def _infer_out_spikes_from_state(state, get_live_W_dyn, sim_time, thr=0.0):
    try:
        W, transpose_flag, _label = get_live_W_dyn()
        if W is None:
            return None
        if transpose_flag:
            W = W.T
        W = np.asarray(W)
        S = _to_time_neuron(state, sim_time)  # (T, in)
        if S.shape[1] != W.shape[0]:
            return None
        Y = S.dot(W)  # (T, out)
        spikes = (Y > thr).astype(float)
        return torch.tensor(spikes, dtype=torch.float32)
    except Exception:
        return None

# --------- animation writer helper (MP4 if ffmpeg else GIF) ---------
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

# -------------------- LIVE weights: deep scan + auto-select --------------------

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

# —— NEW: recursive deep scanner (finds *.value, dicts, feature_index, etc.)
def _iter_weight_candidates(model, max_nodes=5000, max_depth=3):
    """Yield (label, fetch_fn) for all 2-D arrays reachable from model."""
    seen_ids = set()
    q = deque([(model, "model", 0)])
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

        # Direct arrays / tensors
        try:
            if _is_2d_array(obj):
                def _fetch(o=obj):
                    return _safe_to_numpy(o)
                yield path, _fetch
        except Exception:
            pass

        if depth >= max_depth:
            continue

        # Special: .value field (common in BindsNET params)
        try:
            if hasattr(obj, "value") and _is_2d_array(obj.value):
                def _fetch_val(o=obj):
                    return _safe_to_numpy(o.value)
                yield f"{path}.value", _fetch_val
        except Exception:
            pass

        # torch/np scalars, functions: stop
        if isinstance(obj, (types.FunctionType, types.MethodType)):
            continue

        # Dict-like
        try:
            if isinstance(obj, dict):
                for k, v in list(obj.items())[:64]:
                    _enqueue(v, f"{path}[{repr(k)}]", depth + 1)
                continue
        except Exception:
            pass

        # Sequences
        try:
            if isinstance(obj, (list, tuple)):
                for i, v in enumerate(list(obj)[:64]):
                    _enqueue(v, f"{path}[{i}]", depth + 1)
                continue
        except Exception:
            pass

        # Feature-like containers
        for attr in ("feature_index", "_buffers"):
            try:
                sub = getattr(obj, attr, None)
                if isinstance(sub, dict):
                    for k, v in list(sub.items())[:64]:
                        _enqueue(v, f"{path}.{attr}[{repr(k)}]", depth + 1)
            except Exception:
                pass

        # Generic attributes
        try:
            for aname, aval in list(vars(obj).items())[:128]:
                # attr directly
                _enqueue(aval, f"{path}.{aname}", depth + 1)
                # attr.w (common)
                try:
                    w = getattr(aval, "w", None)
                    if _is_2d_array(w):
                        def _fetch_w(a=obj, n=aname):
                            return _safe_to_numpy(getattr(getattr(a, n), "w"))
                        yield f"{path}.{aname}.w", _fetch_w
                except Exception:
                    pass
        except Exception:
            pass

# Preference helpers to pick real weights over masks when deltas tie (first frame)
_PREFER_PATTERNS = ("weights", "exc_out", "w_exc_out", "out_weight")
_DEPRIORITIZE_PATTERNS = ("mask", "in_out_mask")

def _pref_rank(label: str):
    low = any(p in label for p in _PREFER_PATTERNS)
    high = any(p in label for p in _DEPRIORITIZE_PATTERNS)
    if low and not high:
        return 0
    if high and not low:
        return 2
    return 1

def build_weight_resolver(model, in_size, out_size, delta_eps=1e-12,
                          log_source_changes=True, force_label=None,
                          debug_scan_on_start=True):
    """
    Returns closure: get_live_W_dyn() -> (W (np.ndarray), transpose (bool), label (str|None))
    - Deep scans model each call; prefers (in,out) or (out,in).
    - Picks candidate with largest change since last snapshot; ties broken by preference.
    """
    if debug_scan_on_start:
        print("\n[weights-scan] Listing candidate 2-D tensors in STDP_Q_Learning:")
        seen = set()
        for label, fetch in _iter_weight_candidates(model):
            if label in seen:
                continue
            seen.add(label)
            try:
                W0 = fetch()
                shp = tuple(getattr(W0, "shape", ()))
                print(f"  - {label:<60} shape={shp}")
            except Exception as e:
                print(f"  - {label:<60} (error: {e})")
        if not seen:
            print("  (no 2-D tensors found)")

    state = {
        "prev_by_label": {},    # label -> snapshot
        "selected": None,       # (label, transpose_flag)
    }

    def _shape_flag(M):
        s = tuple(getattr(M, "shape", ()))
        if s == (in_size, out_size):
            return True, False
        if s == (out_size, in_size):
            return True, True
        return False, False

    def _fetch_by_label(lbl):
        for label, fetch in _iter_weight_candidates(model):
            if label == lbl:
                W = fetch()
                ok, Tflag = _shape_flag(W)
                if ok:
                    return W, Tflag
                else:
                    raise ValueError(f"forced label found but shape mismatch: {lbl} got {W.shape}")
        raise KeyError(f"forced label not found: {lbl}")

    def get_live_W_dyn():
        # Forced path
        if force_label:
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
                # fall through

        # Auto mode
        best = None  # (score_tuple, label, W, Tflag)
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

                # preference rank to avoid picking masks on first frame
                rank = _pref_rank(label)
                # better if: lower rank, higher delta, then shorter label
                score = (rank, -delta, len(label))
                if (best is None) or (score < best[0]):
                    best = (score, label, W, Tflag)
            except Exception:
                continue

        if not found_any:
            return None, False, None

        if best is None:
            sel = state["selected"]
            if sel is not None:
                label0, T0 = sel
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

# ---- Weights panel drawing (NO TITLE) + change overlay ----
def draw_weights_panel(ax, get_live_W_dyn, delta_eps=1e-12, max_change_points=200000):
    ax.clear()
    apply_transparent(ax)

    W, transpose_flag, label = (None, False, None)
    try:
        W, transpose_flag, label = get_live_W_dyn()
    except Exception:
        W = None

    if W is None:
        ax.text(0.5, 0.5, "Weights unavailable", ha="center", va="center", color=BLUE, transform=ax.transAxes)
        ax.set_xlabel("Out idx"); ax.set_ylabel("In idx")
        return

    try:
        if transpose_flag:
            W = W.T

        W = np.asarray(W)
        is_bool = (W.dtype == np.bool_) or (W.dtype.kind == 'b')

        # heatmap
        Wplot = W.astype(float, copy=False) if is_bool else W
        vmax = max(float(np.max(np.abs(Wplot))), 1e-15)
        ax.imshow(Wplot, interpolation='nearest', aspect='auto', origin='upper',
                  cmap='Blues', vmin=0.0, vmax=vmax)
        ax.set_xlabel("Out idx")
        ax.set_ylabel("In idx")

        # changes overlay
        prev = getattr(draw_weights_panel, "_prev_W", None)
        if prev is not None and prev.shape == W.shape:
            if is_bool or (prev.dtype.kind == 'b'):
                changed_mask = np.logical_xor(W, prev)
            else:
                changed_mask = np.abs(W - prev) > float(delta_eps)
            rr, cc = np.nonzero(changed_mask)
            if rr.size > 0:
                if rr.size > max_change_points:
                    idx = np.random.choice(rr.size, max_change_points, replace=False)
                    rr = rr[idx]; cc = cc[idx]
                ax.scatter(cc, rr, s=1.0, c=ORANGE, marker="s", alpha=0.9)
        setattr(draw_weights_panel, "_prev_W", W.copy())

    except Exception as e:
        ax.text(0.5, 0.5, f"Weights error: {e}", ha="center", va="center", color=BLUE, transform=ax.transAxes)
        ax.set_xlabel("Out idx"); ax.set_ylabel("In idx")

# ---- Auditor (deep) ----
def build_weight_auditor(model, delta_eps=1e-12):
    last_snap = {}

    def _snap_one(label, fetch):
        try:
            W = _safe_to_numpy(fetch())
            if W.ndim != 2:
                return None
            Wf = W.astype(np.float64, copy=False)
            s = float(Wf.sum())
            l2 = float(np.sqrt((Wf**2).sum()))
            mn = float(Wf.min()); mx = float(Wf.max()); mu = float(Wf.mean())

            prev = last_snap.get(label)
            if prev is not None and prev.shape == Wf.shape:
                changed = int(np.count_nonzero(np.abs(Wf - prev) > float(delta_eps)))
                sD = s - float(prev.sum())
                l2D = l2 - float(np.sqrt((prev**2).sum()))
            else:
                changed, sD, l2D = -1, np.nan, np.nan

            last_snap[label] = Wf.copy()
            return (label, tuple(Wf.shape), changed, sD, l2D, mn, mx, mu)
        except Exception:
            return None

    def _snapshot_all():
        rows = []
        for label, fetch in _iter_weight_candidates(model):
            row = _snap_one(label, fetch)
            if row is not None:
                rows.append(row)
        rows.sort(key=lambda r: (r[2] if r[2] > 0 else 0), reverse=True)
        return rows

    def audit(tag="", top_k=12, print_all=False):
        rows = _snapshot_all()
        header = f"\n[WEIGHT-AUDIT {tag}]"
        print(header)
        printed = 0
        for (label, shape, changed, sD, l2D, mn, mx, mu) in rows:
            if print_all or (changed is None) or (changed > 0):
                print(f"  - {label:<60} shape={shape} changed={changed:>7} "
                      f"sumΔ={sD:+.3e} l2Δ={l2D:+.3e} min={mn:.3e} max={mx:.3e} mean={mu:.3e}")
                printed += 1
                if not print_all and printed >= top_k:
                    break
        if printed == 0:
            print("  (no changes detected across candidates)")
    return audit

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
    TASKS             = parameters.get('tasks', [((2, 0), (0, 2)),
                                                ((5, 2), (0, 2))])
    NUM_ACTIONS       = parameters.get('num_actions', 4)

    # Sensible defaults
    WEIGHT_DOT_THRESHOLD = float(parameters.get('weight_plot_threshold', 1e-12))
    EXC_OUT_INIT_MODE    = str(parameters.get('exc_out_init_mode', 'random')).lower()
    LOG_WEIGHTS_EVERY    = int(parameters.get('log_weights_every', 25))
    WEIGHTS_DELTA_EPS    = float(parameters.get('weights_delta_eps', 1e-12))
    LOG_WEIGHT_SRC_CHG   = bool(parameters.get('log_weight_source_changes', True))
    FORCE_WEIGHT_LABEL   = parameters.get('force_weight_source_label', None)
    DEBUG_SCAN_START     = bool(parameters.get('debug_weight_scan_on_start', True))
    AUDIT_EVERY          = int(parameters.get('audit_every', LOG_WEIGHTS_EVERY if LOG_WEIGHTS_EVERY > 0 else 25))
    AUDIT_FULL_ON_START  = bool(parameters.get('audit_full_on_start', True))

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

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
            in_size=n_cells,
            exc_size=EXC_SIZE,
            inh_size=INH_SIZE,
            w_in_exc=w_in_exc,
            w_in_inh=w_in_inh,
            w_exc_exc=w_exc_exc,
            w_exc_inh=w_exc_inh,
            w_inh_exc=w_inh_exc,
            w_inh_inh=w_inh_inh,
            hyper_params=HYPERPARAMS,
        )

        SIM_T = SIM_TIME
        res_spike_trains = torch.zeros(MAZE_SIZE[0], MAZE_SIZE[1], SIM_T, EXC_SIZE + INH_SIZE)

        for x in range(MAZE_SIZE[0]):
            for y in range(MAZE_SIZE[1]):
                gc_xy = gc_spike_trains[x, y]  # (n_cells, SIM_T)
                if gc_xy.ndim != 2 or gc_xy.shape[0] != gc_pop.n_cells or gc_xy.shape[1] != SIM_T:
                    raise ValueError(
                        f"GC spikes at ({x},{y}) have shape {gc_xy.shape}, expected ({gc_pop.n_cells}, {SIM_T})"
                    )
                input_mat = (
                    gc_xy.detach().cpu().numpy().astype(np.float32)
                    if isinstance(gc_xy, torch.Tensor)
                    else np.asarray(gc_xy, dtype=np.float32)
                )
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                if exc_spikes.dim() == 3 and exc_spikes.size(1) == 1:
                    exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim() == 3 and inh_spikes.size(1) == 1:
                    inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim() == 3 and exc_spikes.size(0) == 1 and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.squeeze(0)
                    inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0) != SIM_T and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.transpose(0, 1)
                    inh_spikes = inh_spikes.transpose(0, 1)

                exc_spikes = exc_spikes.to(torch.float32)
                inh_spikes = inh_spikes.to(torch.float32)
                res_spike_trains[x, y] = torch.cat((exc_spikes, inh_spikes), dim=-1)

        if SAVE_FILE:
            with open(f"saves/{SAVE_FILE}", "wb") as f:
                pkl.dump(res_spike_trains, f)
            with open("saves/grid_spikes.pkl", "wb") as f:
                pkl.dump(gc_spike_trains, f)

    else:
        with open(f"saves/{LOAD_FROM_FILE}", "rb") as f:
            res_spike_trains = pkl.load(f)
        with open("saves/grid_spikes.pkl", "rb") as f:
            gc_spike_trains = pkl.load(f)

    # 3) STDP + Q-learning model
    if EXC_OUT_INIT_MODE == 'zeros':
        w_exc_out_init = np.zeros((EXC_SIZE + INH_SIZE, OUT_SIZE), dtype=float)
    else:
        w_exc_out_init = generate_res_out_weights(EXC_SIZE + INH_SIZE, OUT_SIZE, SPARSITIES['exc_out'], RANGES['exc_out'])

    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE))
    model = STDP_Q_Learning(
        in_size=EXC_SIZE + INH_SIZE,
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

    # --- Dynamic weight resolver (deep, prefers real weights)
    get_live_W_dyn = build_weight_resolver(
        model, EXC_SIZE + INH_SIZE, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_source_changes=LOG_WEIGHT_SRC_CHG,
        force_label=FORCE_WEIGHT_LABEL,
        debug_scan_on_start=DEBUG_SCAN_START
    )

    # Auditor
    audit_weights = build_weight_auditor(model, delta_eps=WEIGHTS_DELTA_EPS)

    # -------- Animation figure --------
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12, 6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3, 4)
        weights_ax      = fig.add_subplot(gs[0, 0])
        res_spikes_ax   = fig.add_subplot(gs[1, 0])
        gc_spikes_ax    = fig.add_subplot(gs[1, 1])
        motor_spikes_ax = fig.add_subplot(gs[2, 0])
        maze_ax         = fig.add_subplot(gs[0:3, 2:4])
        for ax in (weights_ax, res_spikes_ax, gc_spikes_ax, motor_spikes_ax, maze_ax):
            apply_transparent(ax)
    else:
        fig = weights_ax = res_spikes_ax = motor_spikes_ax = gc_spikes_ax = maze_ax = None

    # -------- build env per task --------
    def build_env():
        return Grid_Cell_Maze_Environment(
            width=MAZE_SIZE[0],
            height=MAZE_SIZE[1],
            in_spikes=res_spike_trains,
            trace_length=TRACE_LENGTH,
            load_from=ENV_PATH,
        )

    # -------------------- Episode runner -------------------
    def run_episode(env_local, start_coords, goal_xy, animate=False, warmup=False, eps_start=1.0, decay=0.999, writer=None):
        state, coords, _ = env_local.reset(start_coords=start_coords)
        history = []
        eps = float(eps_start)
        out_spikes = None

        last_sum = None
        last_l2  = None

        if not warmup and AUDIT_FULL_ON_START:
            audit_weights(tag=f"episode start baseline s={start_coords} g={goal_xy}", print_all=True)

        for t in count():
            if animate and t >= 0:
                # Clear + redraw all panels
                weights_ax.clear(); res_spikes_ax.clear(); motor_spikes_ax.clear(); gc_spikes_ax.clear(); maze_ax.clear()
                for ax_ in (weights_ax, res_spikes_ax, motor_spikes_ax, gc_spikes_ax, maze_ax):
                    apply_transparent(ax_)

                draw_weights_panel(weights_ax, get_live_W_dyn, delta_eps=WEIGHTS_DELTA_EPS)
                draw_reservoir_raster(res_spikes_ax, state, SIM_TIME, "Reservoir Spikes")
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
                    # Ensure canvas is drawn before grabbing
                    fig.canvas.draw()
                    writer.grab_frame()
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
                    out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)
            else:
                action = np.random.randint(NUM_ACTIONS) if explore else (
                    np.argmax(model.q_table[coords]) if coords in model.q_table else np.random.randint(NUM_ACTIONS)
                )
                out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)

            # env step + learning
            new_state, reward, terminated, new_coords = env_local.step(action)
            delta_Q = model.Q_Learning(coords, action, reward, new_coords)

            if not warmup:
                model.STDP_RL(int(np.sign(delta_Q)), state, out_spikes, action)
                model.reset_state_variables()

                # live weight checksums
                if LOG_WEIGHTS_EVERY > 0 and (t % LOG_WEIGHTS_EVERY == 0):
                    Wcur, Tflag, _lbl = get_live_W_dyn()
                    if Wcur is not None:
                        if Tflag:
                            Wcur = Wcur.T
                        Wcur = np.asarray(Wcur, dtype=np.float64)
                        s = float(Wcur.sum())
                        l2 = float(np.sqrt((Wcur**2).sum()))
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
                    audit_weights(tag=f"t={t+1} after STDP", top_k=12, print_all=False)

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

    # -------------------- Train per (start, goal) with its own Q-table --------------------
    q_tables = {}

    def train_for_task(start, goal, warmup_eps=200, train_eps=NUM_EPISODES):
        env_local = build_env()

        print(f"\n=== Training Q-table for start {start} -> goal {goal} ===")
        q_tables[(start, goal)] = defaultdict(zeros4)
        model.q_table = q_tables[(start, goal)]

        # Warmup (no animation)
        for _ in range(warmup_eps):
            _history, _ = run_episode(env_local, start_coords=start, goal_xy=goal,
                                      animate=False, warmup=True, eps_start=1.0, decay=0.999)

        # Training (per-episode video)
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

        # Save per-task Q-table
        with open(f"saves/qtable_start_{sx}_{sy}__goal_{gx}_{gy}.pkl", "wb") as f:
            pkl.dump(dict(q_tables[(start, goal)]), f)

        # Optional curve
        plt.figure()
        plt.plot(ep_lengths, label=f'start {start} -> goal {goal}', color=BLUE)
        plt.legend()
        plt.title(f"Training Curve (steps) for start {start} -> goal {goal}")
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
        'animate_training': True,                  # saves MP4/GIF to saves/anim/
        'save_file': "5000_res_dana.pkl",         # reservoir spikes cache
        'load_from_file': "5000_res_dana.pkl",    # set None to regenerate
        'num_modules': 5,
        'offsets_per_module': 3,
        'scales': primes,
        'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi],
        'sharpness': 1.25,
        'sim_time': 2000,      # ms
        'exc_size': 3000,
        'inh_size': 1,
        'out_size': 100*4,
        'hyperparams': {
            "exc_refrac": 1,
            "exc_reset": -64,
            "exc_tc_decay": 20,
            "exc_tc_theta_decay": 10_000,
            "exc_theta_plus": 0,
            "exc_thresh": -49,
            "inh_refrac": 1,
            "inh_reset": -64,
            "inh_tc_decay": 10_000,
            "inh_tc_theta_decay": 10_000,
            "inh_theta_plus": 0,
            "inh_thresh": -60,
            "refrac_out": 0,
            "reset_out": -64,
            "tc_decay_out": 20,
            "tc_theta_decay_out": 10_000,
            "theta_plus_out": 0,
            "thresh_out": -49,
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
            'exc_out': 0.2,
            'out_out': 0.0,
        },
        'alpha': 0.01,
        'gamma': 0.99,
        'decay': 0.5,
        'lr': 0.01,
        'trace_length': 0,
        'env_path': None,
        'max_steps': 1000,
        'episodes': 10,
        'video_dir': "saves/anim",
        'tasks': [((2, 0), (9, 7)),
                  ((5, 2), (0, 2))],
        'num_actions': 4,

        # Plot/debug knobs
        'weight_plot_threshold': 1e-12,
        'exc_out_init_mode': 'random',
        'log_weights_every': 25,
        'weights_delta_eps': 1e-12,
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,
        'force_weight_source_label': None,   # leave None; auto prefers real weights

        # Auditor
        'audit_every': 25,
        'audit_full_on_start': True,
    }

    run(params)
