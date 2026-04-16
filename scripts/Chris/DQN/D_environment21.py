# D_environmentnew6_differentqanim_transfer.py
# Adds: final summary plot (white bg), robust episode mean capture (training only),
# best-Q-table selection across tasks, and transfer to a new task.
# UPDATED: unseen-state handling during evaluation + practical fine-tune (eps + early stop).

from collections import defaultdict, deque
from itertools import count
import os
import pickle as pkl
import math
import types
import shutil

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
from D_environmentnew3_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

def zeros4():
    return np.zeros(4, dtype=float)

# ---------------- Colors & small utils ----------------
BLUE   = "#1976d2"
ORANGE = "#ff5722"
GREEN  = "#2e7d32"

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
    ax.set_title(title or f"GC @ (x={x}, y={y})")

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
                for spine in ax.spines.values():
                    spine.set_alpha(1.0)
    except Exception:
        pass

# -------------------- STRONG axis/tick helper (x: 0..7; y: 0..11 top→bottom) --------------------
def set_xy_index_ticks(ax):
    """
    Force axes to:
      x: 0..7 (left→right), stop at 7
      y: 0..11 (top→bottom) -> 0 at top, 11 at bottom
    Works even if env.plot() set its own limits/origin.
    """
    ax.set_xlim(-0.5, 7.5)
    ax.set_xticks(np.arange(0, 8, 1))
    ax.set_xticklabels([str(i) for i in range(8)])

    ax.set_ylim(11.5, -0.5)
    ax.set_yticks(np.arange(0, 12, 1))
    ax.set_yticklabels([str(i) for i in range(12)])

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

        # Special: .value field
        try:
            if hasattr(obj, "value") and _is_2d_array(obj.value):
                def _fetch_val(o=obj):
                    return _safe_to_numpy(o.value)
                yield f"{path}.value", _fetch_val
        except Exception:
            pass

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
                _enqueue(aval, f"{path}.{aname}", depth + 1)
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

    # Relaxed shape: accept any (*, out_size) or (out_size, *)
    def _shape_flag(M):
        s = tuple(getattr(M, "shape", ()))
        if len(s) != 2 or s[0] <= 0 or s[1] <= 0:
            return False, False
        if s[1] == out_size:  # (in, out)
            return True, False
        if s[0] == out_size:  # (out, in)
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
        raise KeyError(f"forced weight label not found: {lbl}")

    def get_live_W_dyn():
        # Forced path (warn once, then fall back)
        if force_label:
            if not hasattr(get_live_W_dyn, "_forced_failed"):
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
                    setattr(get_live_W_dyn, "_forced_failed", True)
            # fall through to auto

        # Auto mode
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
    TASKS             = parameters.get('tasks', [((0, 2), (9, 7)),
                                                ((0, 5), (11, 2)),
                                                ((9, 4), (2, 0)),
                                                ((9, 3), (2, 7))])
    NUM_ACTIONS       = parameters.get('num_actions', 4)

    # NEW: fix NameError (define here from params)
    EXC_OUT_INIT_MODE = str(parameters.get('exc_out_init_mode', 'random')).lower()

    # Debug/scan
    WEIGHTS_DELTA_EPS    = float(parameters.get('weights_delta_eps', 1e-12))
    LOG_WEIGHT_SRC_CHG   = bool(parameters.get('log_weight_source_changes', True))
    FORCE_WEIGHT_LABEL   = parameters.get('force_weight_source_label', None)
    DEBUG_SCAN_START     = bool(parameters.get('debug_weight_scan_on_start', True))

    # Auditor cadence (kept)
    AUDIT_EVERY          = int(parameters.get('audit_every', 25))
    AUDIT_FULL_ON_START  = bool(parameters.get('audit_full_on_start', True))

    # --- Collectors ---
    EP_MEANS_BY_TASK = {}    # (sy, sx, gy, gx) -> [episode_mean_dW]
    TASK_METRICS = {}        # (sy, sx, gy, gx) -> {"ep_steps": [...]}

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # 1) Env size  --------- y=12, x=8 ---------
    base_env = DanaMaze(width=8, height=12, trace_length=TRACE_LENGTH)  # x=8 (0..7), y=12 (0..11)
    MAZE_SIZE = (base_env.width, base_env.height)  # (x, y)

    # 2) Build or load reservoir spikes (unchanged)
    want_load = LOAD_FROM_FILE is not None and os.path.exists(f"saves/{LOAD_FROM_FILE}")
    if not want_load:
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)
        # GC activity
        gc_activity = np.zeros((MAZE_SIZE[0], MAZE_SIZE[1], gc_pop.n_cells))
        for i in range(MAZE_SIZE[0]):
            for j in range(MAZE_SIZE[1]):
                gc_activity[i, j] = gc_pop.activity((i, j))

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

        gc_spike_trains = spike_train_generator(gc_activity, sim_time=SIM_TIME, max_firing_rates=gc_pop.max_firing_rates)

        # Reservoir wiring (unchanged)
        n_cells = gc_pop.n_cells
        def gen(in_size, out_size, sparsity, w_range, negate=False):
            _wmin, wmax = w_range
            w = np.zeros(in_size * out_size)
            n = int(sparsity * in_size * out_size)
            if n > 0:
                w[:n] = 1
                np.random.shuffle(w)
                w *= wmax
            w = w.reshape(in_size, out_size)
            return -w if negate else w

        w_in_exc = gen(n_cells, EXC_SIZE, SPARSITIES['in_exc'], RANGES['in_exc'])
        w_in_inh = gen(n_cells, INH_SIZE, SPARSITIES['in_inh'], RANGES['in_inh'])
        w_exc_exc = gen(EXC_SIZE, EXC_SIZE, SPARSITIES['exc_exc'], RANGES['exc_exc'])
        w_exc_inh = gen(EXC_SIZE, INH_SIZE, SPARSITIES['exc_inh'], RANGES['exc_inh'])
        w_inh_exc = gen(INH_SIZE, EXC_SIZE, SPARSITIES['inh_exc'], RANGES['inh_exc'], negate=True)
        w_inh_inh = gen(INH_SIZE, INH_SIZE, SPARSITIES['inh_inh'], RANGES['inh_inh'], negate=True)

        reservoir = Reservoir(
            in_size=n_cells,
            exc_size=EXC_SIZE,
            inh_size=INH_SIZE,
            w_in_exc=w_in_exc,
            w_in_inh=w_in_inh,
            w_exc_exc=w_exc_exc,
            w_inh_inh=w_inh_inh,
            w_inh_exc=w_inh_exc,
            w_exc_inh=w_exc_inh,
            hyper_params=HYPERPARAMS,
        )

        SIM_T = SIM_TIME
        res_spike_trains = torch.zeros(MAZE_SIZE[0], MAZE_SIZE[1], SIM_T, EXC_SIZE + INH_SIZE)

        for x in range(MAZE_SIZE[0]):
            for y in range(MAZE_SIZE[1]):
                gc_xy = gc_spike_trains[x, y]  # (n_cells, SIM_T)
                input_mat = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                if exc_spikes.dim() == 3 and exc_spikes.size(1) == 1:
                    exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim() == 3 and inh_spikes.size(1) == 1:
                    inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim() == 3 and exc_spikes.size(0) == 1 and exc_spikes.size(1) == SIM_TIME:
                    exc_spikes = exc_spikes.squeeze(0)
                    inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0) != SIM_TIME and exc_spikes.size(1) == SIM_TIME:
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

    # 3) STDP + Q-learning model (unchanged logic)
    if EXC_OUT_INIT_MODE == 'zeros':
        w_exc_out_init = np.zeros((EXC_SIZE + INH_SIZE, OUT_SIZE), dtype=float)
    else:
        def generate_res_out_weights(in_size, out_size, sparsity, w_range):
            _wmin, wmax = w_range
            w = np.zeros(in_size * out_size)
            n = int(sparsity * in_size * out_size)
            if n > 0:
                w[:n] = 1
                np.random.shuffle(w)
                w *= wmax
            return w.reshape(in_size, out_size)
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

    # Weight resolver
    get_live_W_dyn = build_weight_resolver(
        model, EXC_SIZE + INH_SIZE, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_source_changes=LOG_WEIGHT_SRC_CHG,
        force_label=FORCE_WEIGHT_LABEL,
        debug_scan_on_start=DEBUG_SCAN_START
    )

    # -------- Animation figure --------
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12, 6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3, 4)
        weights_ax      = fig.add_subplot(gs[0, 0])  # <- episode summary (mean |ΔW| per RL step)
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

    # Helper: push goal into env if possible (keeps target flexible from TASKS)
    def _apply_goal_to_env(env_obj, goal_xy):
        applied = False
        try:
            if hasattr(env_obj, "set_goal"):
                env_obj.set_goal(goal_xy)
                applied = True
        except Exception:
            pass
        try:
            setattr(env_obj, "goal", goal_xy)
            applied = True
        except Exception:
            pass
        return applied

    # -------------------- Episode runner -------------------
    def run_episode(env_local, start_coords, goal_xy, animate=False, warmup=False, eps_start=1.0, decay=0.999, writer=None):
        # Try to pass goal to reset if supported; otherwise env already has it via _apply_goal_to_env
        try:
            state, coords, _ = env_local.reset(start_coords=start_coords, goal_coords=goal_xy)
        except TypeError:
            state, coords, _ = env_local.reset(start_coords=start_coords)

        history = []
        eps = float(eps_start)
        out_spikes = None

        # Per-episode buffers for panel
        w_series = []      # mean |ΔW| per step
        W_prev   = None    # previous W snapshot for Δ

        for t in count():
            # --- normal panels drawing (weights panel is finalized at end) ---
            if animate and t >= 0:
                res_spikes_ax.clear(); motor_spikes_ax.clear(); gc_spikes_ax.clear(); maze_ax.clear()
                for ax_ in (res_spikes_ax, gc_spikes_ax, motor_spikes_ax, maze_ax):
                    apply_transparent(ax_)

                _solidify_bg_for_gif(fig, (weights_ax, res_spikes_ax, gc_spikes_ax, motor_spikes_ax, maze_ax), maze_ax, writer)

                # reservoir + GC + motor
                draw_reservoir_raster(res_spikes_ax, state, SIM_TIME, "Reservoir Spikes")
                draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, coords[0], coords[1], SIM_TIME, title=f"GC @ {coords}")
                if out_spikes is not None:
                    draw_motor_raster_on_axes_old(motor_spikes_ax, out_spikes, SIM_TIME, "Motor Spikes")
                else:
                    draw_empty_raster(motor_spikes_ax, "Motor Spikes")

                # Draw start/goal + enforce exact axes
                try:
                    sx, sy = start_coords
                    gx, gy = goal_xy
                    env_local.plot(coords, q_table=None, ax=maze_ax, state_behavior=None)
                    set_xy_index_ticks(maze_ax)
                    # start - red circle
                    maze_ax.scatter([sy], [sx], s=110, marker="o",
                                    c="red", edgecolors="black", linewidths=0.8, zorder=6)
                    # goal - green circle
                    maze_ax.scatter([gy], [gx], s=130, marker="o",
                                    c=GREEN, edgecolors="black", linewidths=0.8, zorder=7)
                except Exception:
                    env_local.plot(coords, q_table=None, ax=maze_ax, state_behavior=None)
                    set_xy_index_ticks(maze_ax)

                plt.tight_layout()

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

                # collect real change amount: mean |ΔW| per RL step (episode-local)
                try:
                    W_now, Tflag, _lbl = get_live_W_dyn()
                    if W_now is not None:
                        if Tflag:
                            W_now = W_now.T
                        W_now = np.asarray(W_now, dtype=np.float64)
                        if W_prev is not None and W_prev.shape == W_now.shape:
                            dW = W_now - W_prev
                            mean_abs = float(np.mean(np.abs(dW)))
                            w_series.append(mean_abs)
                        W_prev = W_now.copy()
                except Exception as e:
                    print(f"[weights change collect] warning: {e}")

            eps *= decay
            history.append((coords, action, reward, new_coords, delta_Q))

            # capture frame (weights panel will be drawn at end)
            if animate:
                if writer is not None:
                    fig.canvas.draw()
                    writer.grab_frame()
                else:
                    fig.canvas.draw_idle()
                    plt.pause(0.00001)

            if terminated or t >= MAX_STEPS:
                print("Episode finished after {} timesteps".format(t+1))

                # --- Compute episode summary mean OUTSIDE plotting (robust) ---
                ep_mean_summary = float(np.mean(w_series)) if len(w_series) > 0 else 0.0

                # Draw final episode weights panel (auto-fit axes to data)
                try:
                    if ANIMATE_TRAINING and (weights_ax is not None):
                        weights_ax.clear()
                        apply_transparent(weights_ax)

                        final_steps = len(w_series)
                        final_label = f"RL step (T_end={t+1})"

                        if final_steps == 0:
                            weights_ax.set_title("Mean |ΔW| per RL step (no updates)")
                            weights_ax.set_xlabel(final_label)
                            weights_ax.set_ylabel("mean |ΔW|")
                            weights_ax.set_xlim(-0.5, 0.5)
                            weights_ax.set_ylim(-0.5, 0.5)
                        else:
                            x = np.arange(final_steps, dtype=int)
                            y = np.asarray(w_series, dtype=float)
                            ymin, ymax = float(np.min(y)), float(np.max(y))
                            yrng = ymax - ymin
                            pad = 0.05 * (yrng if yrng > 0 else max(1e-12, abs(ymax) + abs(ymin)))
                            weights_ax.plot(x, y, linewidth=1.6)
                            weights_ax.set_title("Mean |ΔW| per RL step (episode)")
                            weights_ax.set_xlabel(final_label)
                            weights_ax.set_ylabel("mean |ΔW|")
                            weights_ax.set_xlim(-0.5, len(x) - 0.5)
                            weights_ax.set_ylim(ymin - pad, ymax + pad)
                            weights_ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.25)

                        # Save static image too (unchanged behavior)
                        sx, sy = start_coords; gx, gy = goal_xy
                        out_png = f"saves/weights_change_series_s{sx}_{sy}__g{gx}_{gy}.png"
                        plt.savefig(out_png, dpi=200, transparent=True)
                        print(f"[weights panel] saved: {out_png}")

                        # Ensure the final panel appears in the GIF/MP4
                        if animate:
                            if writer is not None:
                                fig.canvas.draw()
                                for _ in range(5):
                                    writer.grab_frame()
                            else:
                                fig.canvas.draw_idle()
                                plt.pause(0.001)

                except Exception as e:
                    print(f"[weights panel final draw] warning: {e}")

                # --- Record per-episode mean for final summary ONLY for training episodes ---
                if not warmup:
                    key = (start_coords[0], start_coords[1], goal_xy[0], goal_xy[1])
                    EP_MEANS_BY_TASK.setdefault(key, []).append(ep_mean_summary)

                break

            state, coords = new_state, new_coords

        return history, eps

    # -------------------- Train per (start, goal) --------------------
    q_tables = {}

    def train_for_task(start, goal, warmup_eps=200, train_eps=NUM_EPISODES):
        env_local = build_env()
        _apply_goal_to_env(env_local, goal)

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
            _apply_goal_to_env(env_local, goal)
            if ANIMATE_TRAINING:
                base = os.path.join(VIDEO_DIR, f"task_s{sx}_{sy}__g{gx}_{gy}_ep_{ep+1:04d}")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation] Saving to: {out_path}")
                with writer.saving(plt.gcf(), out_path, dpi=120):
                    history, _ = run_episode(env_local, start_coords=start, goal_xy=goal,
                                             animate=True, warmup=False, eps_start=0.1, decay=0.999, writer=writer)
            else:
                history, _ = run_episode(env_local, start_coords=start, goal_xy=goal,
                                         animate=True, warmup=False, eps_start=0.1, decay=0.999, writer=None)

            ep_lengths.append(len(history))
            print(f"[Task s{sx},{sy}->g{gx},{gy}] Episode {ep+1}/{train_eps} - Steps: {len(history)}")

        # Save per-task Q-table
        with open(f"saves/qtable_start_{sx}_{sy}__goal_{gx}_{gy}.pkl", "wb") as f:
            pkl.dump(dict(q_tables[(start, goal)]), f)

        # Record metrics
        TASK_METRICS[(start[0], start[1], goal[0], goal[1])] = {"ep_steps": ep_lengths.copy()}

        # Optional learning curve
        plt.figure()
        plt.plot(ep_lengths, label=f'start {start} -> goal {goal}', color=BLUE)
        plt.legend()
        plt.title(f"Training Curve (steps) for start {start} -> goal {goal}")
        plt.savefig(f"saves/training_curve_s{sx}_{sy}__g{gx}_{gy}.png", dpi=200, transparent=True)
        plt.close()

    for (start_xy, goal_xy) in TASKS:
        train_for_task(start_xy, goal_xy, warmup_eps=200, train_eps=NUM_EPISODES)

    # ===== END OF ALL RUNS: single final summary figure across tasks (solid white bg) =====
    if EP_MEANS_BY_TASK:
        fig2 = plt.figure(figsize=(7, 4), facecolor='white')     # solid white figure bg
        ax2 = fig2.add_subplot(111, facecolor='white')           # solid white axes bg
        for (sy, sx, gy, gx), series in EP_MEANS_BY_TASK.items():
            x = np.arange(1, len(series) + 1)
            y = np.asarray(series, dtype=float)
            ax2.plot(x, y, marker='o', linewidth=1.4, label=f's{sy},{sx}→g{gy},{gx}')
        ax2.set_title('Episode mean |ΔW| per step — Final Summary (All Tasks)')
        ax2.set_xlabel('Episode #')
        ax2.set_ylabel('mean |ΔW| per step')
        ax2.grid(True, linestyle='--', linewidth=0.5, alpha=0.25)
        ax2.legend()
        plt.tight_layout()
        out_png_all = 'saves/FINAL_episode_weight_change_ALL_TASKS.png'
        plt.savefig(out_png_all, dpi=200, transparent=False,
                    facecolor=fig2.get_facecolor(), edgecolor='none')
        plt.close(fig2)
        print(f"[FINAL] saved: {out_png_all}")

    # ---- Pick “best” task by fewest average steps over last N episodes ----
    def _avg_last(xs, n=3):
        xs = list(xs)
        return float(np.mean(xs[-n:])) if xs else float("inf")

    best_key = None
    best_score = float("inf")
    for key, m in TASK_METRICS.items():
        score = _avg_last(m.get("ep_steps", []), n=3)
        if score < best_score:
            best_score = score
            best_key = key

    best_q_path = None
    if best_key is not None and best_score < float("inf"):
        sy, sx, gy, gx = best_key
        best_q_path = f"saves/qtable_start_{sy}_{sx}__goal_{gy}_{gx}.pkl"
        print(f"[BEST] {best_key} with avg last-3 steps = {best_score:.1f}")
        print(f"[BEST] Path: {best_q_path}")
        try:
            shutil.copyfile(best_q_path, "saves/best_qtable.pkl")
            best_q_path = "saves/best_qtable.pkl"
            print("[BEST] Copied to saves/best_qtable.pkl")
        except Exception as e:
            print(f"[BEST] Copy failed: {e}")
    else:
        print("[BEST] No metrics found; skipping best-table selection.")

    # ---- Transfer helpers ----
    def load_qtable_as_defaultdict(path):
        with open(path, "rb") as f:
            data = pkl.load(f)
        return defaultdict(zeros4, data)

    def apply_qtable_to_new_task(qtable_path, new_start, new_goal):
        """
        Use a pre-trained Q-table as the initial policy for a new start/goal.
        Replaces model.q_table so the new task starts from that policy.
        Returns a fresh env configured with the new goal.
        """
        env_local = Grid_Cell_Maze_Environment(
            width=MAZE_SIZE[0], height=MAZE_SIZE[1],
            in_spikes=res_spike_trains, trace_length=TRACE_LENGTH, load_from=ENV_PATH
        )
        _apply_goal_to_env(env_local, new_goal)
        pretrained = load_qtable_as_defaultdict(qtable_path)
        model.q_table = pretrained
        print(f"[TRANSFER] Loaded Q-table from {qtable_path} for new task {new_start}->{new_goal}")
        return env_local

    # UPDATED: evaluation that explores randomly if the Q-row is all zeros
    def evaluate_greedy(qtable_dd, env_obj, start_xy, goal_xy, episodes=5, max_steps=1000):
        def pick_action(qrow):
            # If unseen state (all zero Q-values), choose a random action instead of always 0
            if np.allclose(qrow, 0.0):
                return np.random.randint(NUM_ACTIONS)
            return int(np.argmax(qrow))

        totals = []
        for _ in range(episodes):
            try:
                _state, coords, _ = env_obj.reset(start_coords=start_xy, goal_coords=goal_xy)
            except TypeError:
                _state, coords, _ = env_obj.reset(start_coords=start_xy)
            steps = 0
            for t in range(max_steps):
                a = pick_action(qtable_dd[coords])
                _state2, _r, done, new_coords = env_obj.step(a)
                coords = new_coords
                steps += 1
                if done:
                    break
            totals.append(steps)
        return float(np.mean(totals)) if totals else float("inf")

    # ---- Example transfer to a new task (edit NEW_TASK as you like) ----
    NEW_TASK = ((9, 4), (9, 7))  # (start_y, start_x) -> (goal_y, goal_x)
    if best_q_path and os.path.exists(best_q_path):
        env_new = apply_qtable_to_new_task(best_q_path, NEW_TASK[0], NEW_TASK[1])
        avg_steps = evaluate_greedy(model.q_table, env_new, NEW_TASK[0], NEW_TASK[1], episodes=5, max_steps=MAX_STEPS)
        print(f"[TRANSFER-EVAL] New task {NEW_TASK}: avg greedy steps over 5 eps = {avg_steps:.1f}")

        # UPDATED: practical fine-tuning with modest exploration and early stop
        print("[TRANSFER] Fine-tuning on new task for 20 episodes with modest exploration...")
        ep_lengths = []
        stuck = 0
        for ep in range(20):  # give it a real chance to discover reward
            history, _ = run_episode(
                env_new,
                start_coords=NEW_TASK[0],
                goal_xy=NEW_TASK[1],
                animate=False,
                warmup=False,
                eps_start=0.20,   # more exploration at start
                decay=0.995,      # slower decay to keep exploring
                writer=None
            )
            ep_len = len(history)
            ep_lengths.append(ep_len)

            # Early-stop if clearly stuck
            if ep_len >= MAX_STEPS:
                stuck += 1
                if stuck >= 3:
                    print("[TRANSFER] Aborting fine-tune early: 3 consecutive max-length episodes.")
                    break
            else:
                stuck = 0

        sx, sy = NEW_TASK[0]; gx, gy = NEW_TASK[1]
        out_ft = f"saves/qtable_transfer_start_{sx}_{sy}__goal_{gx}_{gy}.pkl"
        with open(out_ft, "wb") as f:
            pkl.dump(dict(model.q_table), f)
        print(f"[TRANSFER] Saved fine-tuned table: {out_ft}")
        print(f"[TRANSFER] Steps per episode (fine-tune): {ep_lengths}")
    else:
        print("[TRANSFER] No best Q-table available; skipping transfer demo.")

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
            "exc_tc_decay_out": 20,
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

        # --- Put up to 8 (or more) tasks here; (y,x) pairs; y∈[0,11], x∈[0,7]
        'tasks': [((0, 2), (9, 7)),
                 ((0, 5), (11, 2)),
                 ((9, 4), (2, 0)),
                 ((9, 3), (2, 7))],

        'video_dir': "saves/anim",
        'num_actions': 4,

        # 'force_weight_source_label': 'model.weights.value',
        'force_weight_source_label': None,

        # Scanner/auditor
        'weights_delta_eps': 1e-12,
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,

        # Auditor cadence
        'audit_every': 25,
        'audit_full_on_start': True,

        # Initialization mode used above (prevents NameError)
        'exc_out_init_mode': 'random',
    }

    SIM_TIME = params['sim_time']
    EXC_SIZE = params['exc_size']
    INH_SIZE = params['inh_size']
    OUT_SIZE = params['out_size']
    TRACE_LENGTH = params['trace_length']
    run(params)
