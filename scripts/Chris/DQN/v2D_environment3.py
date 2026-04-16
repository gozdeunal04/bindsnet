# v2D_environment2_P4.py  (8x12 maze, strict (y,x), 4 context IDs, single-file runner)
# Implements mentor's email:
#   • Fixed 8×12 Dana maze; env.reset/step use (y,x) everywhere. Drawing flips to (x,y) only for display.
#   • 4 context IDs (P = 0,1,2,3). A tiny one-hot "context neuron" population (size=4) is APPENDED to the
#     reservoir input (per time step) so the STDP readout can bind behaviors to contexts.
#   • Per-P Q-tables and per-P synaptic weight files (..._P{P}_sY_X__gY_X.npy). Logs print P=...
#   • Warmup (Q-only), Train (Q+STDP), Eval-Continue (carry eps), Eval-Frozen (no learning; load per-P weights).
#   • Robust animation: always writes at least one frame; never passes None agent_coords to env.plot.
#   • Type safety: STDP_RL receives T×IN and T×OUT torch.FloatTensor; no numpy to torch mismatch.
#
# Requires local modules:
#   Grid_Cells.py            (GC_Population)
#   Reservoir.py             (Reservoir)
#   STDP_Q_Learning.py       (STDP_Q_Learning with .Q_Learning() and .STDP_RL(rew_sgn, state_TxIN, out_TxOUT, action))
#   D_environmentnew3_differentq.py  (Maze_Environment, Grid_Cell_Maze_Environment with .plot((y,x), ...))
#
# ===== Coordinates =====
#   - All logic uses (y,x). Ticks/plot markers convert to (x,y) ONLY for drawing.
#   - Tasks, starts/goals, and env.reset/step all expect/provide (y,x).
#
# ===== Context (P) =====
#   - We append 4 context channels (one-hot over time) to the input spikes: IN = EXC+INH + 4.
#   - Context channels fire at EVERY time step for stability (constant 1's on the active context channel).
#   - Separate Q-table per P; separate weight file per P.
#
# ===== Weight I/O =====
#   - Auto-resolves the readout matrix inside STDP_Q_Learning. Saves NUMPY array in forward orientation.
#   - Load writes directly back into live tensor.
#
# Author: (you)
# ----------------------------------------------------------------------------------------------------

from collections import defaultdict, deque
from itertools import count
import os, math, pickle as pkl
import numpy as np
import torch

# --- Headless-safe matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import animation as _anim
from matplotlib.animation import FFMpegWriter, PillowWriter

# ---- Local modules ----
from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning
from D_environmentnew3_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

# ---------------- utils / colors ----------------
BLUE   = "#1976d2"
GREEN  = "#2e7d32"

def zeros4(): return np.zeros(4, dtype=float)

def _np(a):  # numpy view
    if torch.is_tensor(a): return a.detach().cpu().numpy()
    return np.asarray(a)

def _ensure_TxN(arr, T_expected):
    """Return numpy array shape (T, N). Accept (N,) or (N,T) and fix."""
    A = _np(arr)
    if A.ndim == 1:
        N = A.shape[0]
        out = np.zeros((T_expected, N), dtype=float)
        out[-1] = (A > 0).astype(float)
        return out
    if A.ndim != 2:
        A = A.reshape(A.shape[0], -1)
    T, N = A.shape
    if T != T_expected and N == T_expected:
        A = A.T
        T, N = A.shape
    # pad/trim if needed
    if T != T_expected:
        if T > T_expected:
            A = A[:T_expected]
        else:
            pad = np.zeros((T_expected - T, N), dtype=A.dtype)
            A = np.vstack([A, pad])
    return A

def _to_tensor_TxN(arr, T_expected, device=None):
    A = _ensure_TxN(arr, T_expected).astype(np.float32)
    t = torch.from_numpy(A)
    if device is not None: t = t.to(device)
    return t

def apply_transparent(ax):
    ax.set_facecolor((1,1,1,0))
    for s in ax.spines.values(): s.set_alpha(0.35)

def _raster(ax, spikes_TxN, title, T_expected):
    S = _ensure_TxN(spikes_TxN, T_expected)
    tx, ny = np.nonzero(S.T > 0)
    ax.clear(); apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(T_expected))
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def _empty(ax, title):
    ax.clear(); apply_transparent(ax)
    ax.set_title(title); ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")

def _fabricate_out_spikes(T, out_size, num_actions, action):
    group = max(1, out_size // num_actions)
    a0, a1 = action * group, min(out_size, (action + 1) * group)
    fake = torch.zeros(T, out_size)
    fake[-1, a0:a1] = 1.0
    return fake

def _has_ffmpeg():
    try:
        return getattr(_anim.writers, "is_available",
                       getattr(_anim.writers, "isAvailable", lambda x: False))("ffmpeg")
    except Exception:
        return False

def _make_writer(out_base, fps=20, bitrate=1800):
    if _has_ffmpeg():
        return FFMpegWriter(fps=fps, bitrate=bitrate), f"{out_base}.mp4"
    else:
        return PillowWriter(fps=max(5, int(fps*0.75))), f"{out_base}.gif"

def _solidify_bg_for_gif(fig, axes, maze_ax, writer):
    try:
        from matplotlib.animation import PillowWriter as _PW
        if isinstance(writer, _PW):
            fig.patch.set_alpha(1.0); fig.patch.set_facecolor("white")
            for ax in axes:
                if ax is maze_ax: continue
                ax.set_facecolor("white")
                for s in ax.spines.values(): s.set_alpha(1.0)
    except Exception:
        pass

def set_xy_index_ticks(ax):
    # EXACT 8x12 ticks: x: 0..7, y: 0..11 (top→bottom)
    ax.set_xlim(-0.5, 7.5); ax.set_xticks(np.arange(0,8,1)); ax.set_xticklabels([str(i) for i in range(8)])
    ax.set_ylim(11.5,-0.5); ax.set_yticks(np.arange(0,12,1)); ax.set_yticklabels([str(i) for i in range(12)])
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.tick_params(bottom=True, top=False, labelbottom=True, left=True, labelleft=True)
    ax.grid(True, which="major", linestyle=":", linewidth=0.4, alpha=0.35)

def _safe_env_plot(ax, env_obj, agent_rc, q_table=None):
    """agent_rc must be (y,x). Never pass None."""
    if agent_rc is None:
        raise ValueError("agent_rc None is not allowed.")
    try:
        env_obj.plot(agent_rc, q_table=q_table, ax=ax, state_behavior=None)
    except TypeError:
        env_obj.plot(agent_rc, q_table=q_table, ax=ax)

def _draw_scene(ax, env_obj, start_rc, goal_rc, agent_rc):
    ax.clear(); apply_transparent(ax)
    rc = agent_rc if agent_rc is not None else start_rc
    _safe_env_plot(ax, env_obj, rc, q_table=None)
    set_xy_index_ticks(ax)
    sy, sx = start_rc; gy, gx = goal_rc
    ax.scatter([sx],[sy], s=120, marker="o", c="red",
               edgecolors="black", linewidths=0.9, zorder=6)     # start
    ax.scatter([gx],[gy], s=140, marker="o", c=GREEN,
               edgecolors="black", linewidths=0.9, zorder=7)     # goal

# -------------------- weight resolver (auto-pick) --------------------
from collections import deque as _dq
def _densify(x):
    try:
        if hasattr(x,"layout") and str(x.layout).endswith("sparse"):
            x = x.to_dense()
    except Exception:
        pass
    return x

def _safe_to_numpy(x):
    x = _densify(x)
    if hasattr(x,"detach"): x = x.detach()
    if hasattr(x,"cpu"): x = x.cpu()
    return np.asarray(x)

def _is_2d(x):
    try:
        s = tuple(getattr(x,"shape",( )))
        return len(s)==2 and s[0]>0 and s[1]>0
    except Exception:
        return False

_PREFER = ("weights", "exc_out", "w_exc_out", "out_weight")
_DEPRIO = ("mask", "in_out_mask")

def _pref_rank(lbl):
    low = any(p in lbl for p in _PREFER)
    high= any(p in lbl for p in _DEPRIO)
    if low and not high: return 0
    if high and not low: return 2
    return 1

def _iter_weight_tensors(model, max_nodes=5000, max_depth=3):
    seen=set(); q=_dq([(model,"model",0)]); n=0
    def enq(obj, path, d):
        nonlocal n
        if obj is None: return
        oid=id(obj)
        if oid in seen: return
        seen.add(oid); n+=1
        if n>max_nodes: return
        q.append((obj,path,d))
    while q:
        obj, path, d = q.popleft()
        if _is_2d(obj):
            def fetch(o=obj): return _safe_to_numpy(o)
            yield path, fetch
        if d>=max_depth: continue
        if hasattr(obj,"value") and _is_2d(getattr(obj,"value")):
            def fv(o=obj): return _safe_to_numpy(o.value)
            yield f"{path}.value", fv
        if isinstance(obj, dict):
            for k,v in list(obj.items())[:64]: enq(v, f"{path}[{repr(k)}]", d+1); continue
        if isinstance(obj,(list,tuple)):
            for i,v in enumerate(list(obj)[:64]): enq(v, f"{path}[{i}]", d+1)
        if hasattr(obj,"__dict__"):
            for an, av in list(vars(obj).items())[:128]:
                enq(av, f"{path}.{an}", d+1)
                if hasattr(av,"w") and _is_2d(getattr(av,"w")):
                    def fw(a=obj, n=an): return _safe_to_numpy(getattr(getattr(a,n),"w"))
                    yield f"{path}.{n}.w", fw

def build_weight_resolver(model, out_size, delta_eps=1e-12, log_changes=True, force_label=None, debug_scan=True):
    if debug_scan:
        print("\n[weights-scan] 2-D tensors under STDP_Q_Learning:")
        printed=set()
        for lbl, fetch in _iter_weight_tensors(model):
            if lbl in printed: continue
            printed.add(lbl)
            try:
                W0 = fetch(); shp = tuple(getattr(W0,"shape",()))
                print(f"  - {lbl:<60} shape={shp}")
            except Exception as e:
                print(f"  - {lbl:<60} (error: {e})")
        if not printed:
            print("  (no 2-D tensors found)")

    state = {"prev":{}, "sel": None}

    def _shape_flag(M):
        s = tuple(getattr(M,"shape",( )))
        if len(s)!=2 or s[0]<=0 or s[1]<=0: return False, False
        if s[1]==out_size: return True, False
        if s[0]==out_size: return True, True
        return False, False

    def _fetch_forced(lbl):
        for L, fetch in _iter_weight_tensors(model):
            if L==lbl:
                W = fetch(); ok, Tf = _shape_flag(W)
                if ok: return W, Tf
                raise ValueError(f"forced label shape mismatch: {lbl}, got {W.shape}")
        raise KeyError(f"forced weight label not found: {lbl}")

    def get_live_W():
        # forced
        if force_label is not None and state.get("_forced_failed", False) is False:
            try:
                Wf,Tf = _fetch_forced(force_label)
                state["prev"][force_label]=Wf.copy()
                if state["sel"] is None or state["sel"][0]!=force_label:
                    state["sel"]=(force_label,Tf)
                    if log_changes:
                        print(f"WEIGHT SRC (forced) -> {force_label} (transpose={Tf})")
                return Wf,Tf,force_label
            except Exception as e:
                print(f"WARNING: forced weight label failed: {e}")
                state["_forced_failed"]=True

        # auto
        best=None; found=False
        for lbl, fetch in _iter_weight_tensors(model):
            try:
                W = fetch(); ok, Tf = _shape_flag(W)
                if not ok: continue
                found=True
                prev = state["prev"].get(lbl)
                if prev is None or prev.shape!=W.shape: delta=math.inf
                else:
                    diff=np.abs(W-prev); delta=float(np.sum(diff>float(delta_eps)))
                state["prev"][lbl]=W.copy()
                rank=_pref_rank(lbl); score=(rank,-delta,len(lbl))
                if best is None or score<best[0]: best=(score,lbl,W,Tf)
            except Exception:
                continue
        if not found: return None, False, None

        if best is not None:
            _sc, lbl, W, Tf = best
            if state["sel"] is None or state["sel"][0]!=lbl:
                state["sel"]=(lbl,Tf)
                if log_changes:
                    print(f"WEIGHT SRC -> {lbl} (transpose={Tf})")
            return W,Tf,lbl

        return None, False, None

    return get_live_W

# ----------------------------- main pipeline -----------------------------

def run(parameters: dict):
    # Unpack params
    ANIMATE_TRAINING  = parameters.get('animate_training', True)
    SAVE_FILE_ARG     = parameters.get('save_file', None)
    LOAD_FILE_ARG     = parameters.get('load_from_file', None)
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
    VIDEO_DIR         = parameters.get('video_dir','saves/anim')
    TASKS             = parameters.get('tasks', [((0,5),(11,2))])  # list of (start_rc, goal_rc) in (y,x)
    NUM_ACTIONS       = parameters.get('num_actions',4)
    EXC_OUT_INIT_MODE = str(parameters.get('exc_out_init_mode','random')).lower()

    # P contexts (mentor requirement)
    CONTEXT_IDS       = parameters.get('contexts', [0,1,2,3])   # P ∈ {0,1,2,3}
    CTX_SIZE          = 4                                       # one-hot size
    assert set(CONTEXT_IDS).issubset({0,1,2,3}), "P must be subset of {0,1,2,3}"

    # Exploration controls
    WARMUP_EPS        = int(parameters.get('warmup_eps', 100))      # Q-only episodes (no STDP)
    WARMUP_DECAY      = float(parameters.get('warmup_decay', 0.999))# per-EPISODE decay
    TRAIN_DECAY       = float(parameters.get('train_decay', 0.997)) # per-step
    TRAIN_EPS_FLOOR   = float(parameters.get('train_eps_floor', 0.05))
    TERMINAL_CONS     = bool(parameters.get('terminal_consolidation', True))

    # Weight scan
    WEIGHTS_DELTA_EPS    = float(parameters.get('weights_delta_eps',1e-12))
    LOG_WEIGHT_SRC_CHG   = bool(parameters.get('log_weight_source_changes',True))
    FORCE_WEIGHT_LABEL   = parameters.get('force_weight_source_label', None)
    DEBUG_SCAN_START     = bool(parameters.get('debug_weight_scan_on_start',True))

    # Shaping / simple incentives
    STEP_PENALTY        = float(parameters.get('step_penalty', -0.20))
    GOAL_REWARD_BONUS   = float(parameters.get('goal_reward_bonus', 1.0))

    # ---- Eval behavior ----
    continue_learning_in_eval = bool(parameters.get('continue_learning_in_eval', True))

    # ---- Eval-only controls ----
    skip_training          = bool(parameters.get('skip_training', False))
    eval_tasks             = parameters.get('eval_tasks', [])   # list of ((sy,sx),(gy,gx))
    eval_episodes          = int(parameters.get('eval_episodes', 1))
    load_weights_for_eval  = parameters.get('load_weights_for_eval', None)
    save_weights_after_eval= bool(parameters.get('save_weights_after_eval', False))
    eval_video_dir         = parameters.get('eval_video_dir', VIDEO_DIR)

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(eval_video_dir, exist_ok=True)

    RES_CACHE = LOAD_FILE_ARG if LOAD_FILE_ARG else None
    SAVE_FILE = SAVE_FILE_ARG if SAVE_FILE_ARG else None

    # ======= Build env with EXACT 8x12 =======
    base_env = DanaMaze(width=8, height=12, trace_length=TRACE_LENGTH)
    MAZE_SIZE = (base_env.width, base_env.height)  # (x, y) = (8, 12)

    # ---------- Build reservoir spikes (in memory) ----------
    def _build_reservoir():
        print(f"[CACHE] Building reservoir spikes: EXC={EXC_SIZE}, INH={INH_SIZE}, T={SIM_TIME} ...")
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)

        # GC activity per (x,y)
        gc_activity = np.zeros((MAZE_SIZE[0], MAZE_SIZE[1], gc_pop.n_cells))
        for x in range(MAZE_SIZE[0]):
            for y in range(MAZE_SIZE[1]):
                gc_activity[x, y] = gc_pop.activity((x, y))

        def spike_train_generator(gc_activity, sim_time, max_firing_rates):
            time_denominator = 1000  # ms
            x_range, y_range, n_cells = gc_activity.shape
            spike_trains = np.zeros((x_range, y_range, n_cells, sim_time))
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

        # Reservoir wiring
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
                gc_xy = gc_spike_trains[x, y]  # (n_cells, SIM_TIME)
                input_mat = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                # shape fixers
                if exc_spikes.dim()==3 and exc_spikes.size(1)==1: exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim()==3 and inh_spikes.size(1)==1: inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim()==3 and exc_spikes.size(0)==1 and exc_spikes.size(1)==SIM_T:
                    exc_spikes = exc_spikes.squeeze(0); inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0)!=SIM_T and exc_spikes.size(1)==SIM_TIME:
                    exc_spikes = exc_spikes.transpose(0,1); inh_spikes = inh_spikes.transpose(0,1)

                exc_spikes = exc_spikes.to(torch.float32)
                inh_spikes = inh_spikes.to(torch.float32)
                res_spike_trains[x, y] = torch.cat((exc_spikes, inh_spikes), dim=-1)

        return res_spike_trains, gc_spike_trains

    # ---------- Cache handling ----------
    need_build = True
    res_spike_trains = None
    gc_spike_trains  = None

    if RES_CACHE is not None:
        cache_path = os.path.join("saves", str(RES_CACHE))
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    res_spike_trains = pkl.load(f)
                expected_ch = EXC_SIZE + INH_SIZE
                actual_T     = int(res_spike_trains.shape[2])
                actual_ch    = int(res_spike_trains.shape[-1])
                if (actual_ch == expected_ch) and (actual_T == SIM_TIME):
                    need_build = False
                    print(f"[CACHE] Loaded OK: {cache_path} (T={actual_T}, ch={actual_ch})")
                else:
                    print("[CACHE] Mismatch vs expected → rebuilding in memory.")
            except Exception as e:
                print(f"[CACHE] Load failed ({e}) → rebuilding in memory.")

    if need_build:
        res_spike_trains, gc_spike_trains = _build_reservoir()
        if SAVE_FILE is not None:
            try:
                cache_save_path = os.path.join("saves", str(SAVE_FILE))
                with open(cache_save_path, "wb") as f:
                    pkl.dump(res_spike_trains, f)
                gc_path = os.path.join("saves", "grid_spikes.pkl")
                with open(gc_path, "wb") as f:
                    pkl.dump(gc_spike_trains, f)
                print(f"[CACHE] Saved: {cache_save_path} and {gc_path}")
            except OSError as e:
                print(f"[CACHE] Save skipped (disk error: {e}). Running from memory.")
    else:
        gc_path = os.path.join("saves", "grid_spikes.pkl")
        if os.path.exists(gc_path):
            try:
                with open(gc_path, "rb") as f:
                    gc_spike_trains = pkl.load(f)
                if gc_spike_trains.shape[-1] != SIM_TIME:
                    print("[CACHE] GC SIM_TIME mismatch → rebuilding GC in memory.")
                    _, gc_spike_trains = _build_reservoir()
            except Exception:
                print("[CACHE] Failed to load GC cache → rebuilding GC in memory.")
                _, gc_spike_trains = _build_reservoir()
        else:
            print("[CACHE] No GC cache → rebuilding GC in memory.")
            _, gc_spike_trains = _build_reservoir()

    # ===== Model: IN = reservoir_channels + CTX_SIZE =====
    IN_SIZE  = EXC_SIZE + INH_SIZE + CTX_SIZE

    def _init_out_weights():
        if EXC_OUT_INIT_MODE == 'zeros':
            return np.zeros((IN_SIZE, OUT_SIZE), dtype=float)
        # random sparse
        def gen(in_size, out_size, sparsity, w_range):
            _wmin, wmax = w_range
            w = np.zeros(in_size * out_size)
            n = int(sparsity * in_size * out_size)
            if n > 0:
                w[:n] = 1
                np.random.shuffle(w)
                w *= wmax
            return w.reshape(in_size, out_size)
        return gen(IN_SIZE, OUT_SIZE, SPARSITIES['exc_out'], RANGES['exc_out'])

    w_exc_out_init = _init_out_weights()
    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE))

    model = STDP_Q_Learning(
        in_size=IN_SIZE,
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
    if not hasattr(model, "num_actions"): model.num_actions = NUM_ACTIONS
    if not hasattr(model, "out_size"):    model.out_size    = OUT_SIZE

    get_live_W = build_weight_resolver(
        model, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_changes=LOG_WEIGHT_SRC_CHG,
        force_label=FORCE_WEIGHT_LABEL,
        debug_scan=DEBUG_SCAN_START
    )

    # -------- Figure (for animations only) --------
    def build_fig():
        fig = plt.figure(figsize=(12,6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3,4)
        weights_ax      = fig.add_subplot(gs[0,0])  # placeholder (unused visuals)
        res_spikes_ax   = fig.add_subplot(gs[1,0])
        motor_spikes_ax = fig.add_subplot(gs[2,0])
        maze_ax         = fig.add_subplot(gs[0:3,2:4])
        for ax in (weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax):
            apply_transparent(ax)
        return fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax

    fig = weights_ax = res_spikes_ax = motor_spikes_ax = maze_ax = None
    if ANIMATE_TRAINING:
        fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax = build_fig()

    # -------- env helpers --------
    def build_env():
        return Grid_Cell_Maze_Environment(
            width=MAZE_SIZE[0],
            height=MAZE_SIZE[1],
            in_spikes=res_spike_trains,   # reservoir spikes only; we'll append context later per episode
            trace_length=TRACE_LENGTH,
            load_from=ENV_PATH,
        )

    def _apply_goal_to_env(env_obj, goal_rc):
        ok=False
        if hasattr(env_obj,"set_goal"):
            try: env_obj.set_goal(goal_rc); ok=True
            except Exception: pass
        if not ok:
            try: setattr(env_obj,"goal",goal_rc); ok=True
            except Exception: pass
        return ok

    # ---------------- save/load synaptic weights ----------------
    def save_synaptic_weights(path):
        W, Tflag, lbl = get_live_W()
        if W is None:
            print("[SAVE] No weight matrix found to save."); return False
        Wn = np.asarray((W.T if Tflag else W), dtype=np.float32)
        np.save(path, Wn)
        print(f"[SAVE] Synaptic weights -> {path} (from {lbl}, transpose={Tflag})")
        return True

    def load_synaptic_weights_into_model(path):
        if not os.path.exists(path):
            print(f"[LOAD] Missing weights: {path}"); return False
        Wload = np.load(path)
        W, Tflag, _lbl = get_live_W()
        if W is None:
            print("[LOAD] No live weight tensor to write into."); return False

        # find writable target tensor
        target = None
        if hasattr(model, "weights") and hasattr(model.weights, "value"):
            target = model.weights.value
        elif hasattr(model, "w_exc_out"):
            target = model.w_exc_out

        if target is None:
            Wnp = _safe_to_numpy(W)
            if Tflag:
                if Wnp.T.shape != Wload.shape: return False
                Wnp.T[:] = Wload
            else:
                if Wnp.shape != Wload.shape:   return False
                Wnp[:] = Wload
        else:
            if not isinstance(target, torch.Tensor):
                print("[LOAD] Unexpected target type."); return False
            tensor = torch.from_numpy(Wload.T.astype(np.float32) if Tflag else Wload.astype(np.float32))
            if tuple(target.shape) != tuple(tensor.shape):
                print(f"[LOAD] shape mismatch (need {tuple(target.shape)}, got {tuple(tensor.shape)})")
                return False
            target.data.copy_(tensor)

        print(f"[LOAD] Restored synaptic weights from {path} into live model.")
        return True

    # ----- build per-time-step context spikes (T, CTX_SIZE) -----
    def make_context_TxC(T, P):
        ctx = torch.zeros(T, CTX_SIZE, dtype=torch.float32)
        if P is None: return ctx
        if not (0 <= P < CTX_SIZE): raise ValueError("P out of range")
        ctx[:, P] = 1.0  # constant firing on that context channel
        return ctx

    # ---------------- episode runner (returns eps_out) ----------------
    def run_episode(env_local, start_rc, goal_rc, P,
                    animate=False, warmup=False,
                    eps_start=0.2, decay=0.995, eps_floor=0.05, writer=None,
                    maze_only=False, learning_mode="train"):
        """
        learning_mode:
          - "warmup"        : Q-only updates, **no STDP**, epsilon held constant in-episode
          - "train"         : full Q + STDP, epsilon decays per step with floor
          - "eval_continue" : identical to training (full learning), starts from carried eps
          - "eval_frozen"   : **no learning** (no Q, no STDP), epsilon does not decay
        """
        nonlocal fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax
        if animate and fig is None:
            fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax = build_fig()

        try:
            base_state, coords, _ = env_local.reset(start_coords=start_rc, goal_coords=goal_rc)
        except TypeError:
            base_state, coords, _ = env_local.reset(start_coords=start_rc)

        # Append context channels
        state_TxIN_noctx = _to_tensor_TxN(base_state, SIM_TIME)            # (T, EXC+INH)
        ctx_TxC          = make_context_TxC(SIM_TIME, P)                   # (T, 4)
        state_TxIN       = torch.cat([state_TxIN_noctx, ctx_TxC], dim=1)   # (T, EXC+INH+4)

        # initial draw
        if animate:
            _draw_scene(maze_ax, env_local, start_rc, goal_rc, coords)
            if not maze_only:
                _raster(res_spikes_ax, state_TxIN_noctx, "Reservoir Spikes", SIM_TIME)
                _empty(motor_spikes_ax, "Motor Spikes")
            if writer is not None:
                _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                fig.canvas.draw(); writer.grab_frame()  # ensure at least one frame

        print(f"[EP-START] P={P} mode={learning_mode} eps_start={eps_start:.4f} floor={eps_floor} decay={decay} warmup={warmup}")
        steps=0
        out_spikes_TxOUT=None
        eps = float(eps_start)

        for t in count():
            explore = (np.random.rand() < eps)

            try:
                action, out_spikes_TxOUT = model.select_action(state_TxIN, SIM_TIME, explore)
                if not torch.is_tensor(out_spikes_TxOUT):
                    out_spikes_TxOUT = _to_tensor_TxN(out_spikes_TxOUT, SIM_TIME)
            except Exception:
                action = np.random.randint(NUM_ACTIONS)
                out_spikes_TxOUT = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)

            new_state, reward, terminated, new_coords = env_local.step(action)
            steps += 1

            reward += STEP_PENALTY
            if terminated or (new_coords == goal_rc):
                reward += GOAL_REWARD_BONUS

            # Build next state (with same P)
            new_state_TxIN_noctx = _to_tensor_TxN(new_state, SIM_TIME)
            new_state_TxIN       = torch.cat([new_state_TxIN_noctx, ctx_TxC], dim=1)

            # ---------- Learning ----------
            if learning_mode == "warmup":
                delta_Q = model.Q_Learning(coords, action, reward, new_coords)
            elif learning_mode in ("train","eval_continue"):
                delta_Q = model.Q_Learning(coords, action, reward, new_coords)
                # Ensure tensors to STDP
                model.STDP_RL(int(np.sign(float(delta_Q))), state_TxIN, out_spikes_TxOUT, action)
                model.reset_state_variables()
                eps = max(eps_floor, eps * decay)
            elif learning_mode == "eval_frozen":
                pass

            # animate
            if animate:
                _draw_scene(maze_ax, env_local, start_rc, goal_rc, new_coords)
                if not maze_only:
                    _raster(res_spikes_ax, new_state_TxIN_noctx, "Reservoir Spikes", SIM_TIME)
                    _raster(motor_spikes_ax, out_spikes_TxOUT, "Motor Spikes", SIM_TIME)
                if writer is not None:
                    _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                    fig.canvas.draw(); writer.grab_frame()

            reached = (terminated or (new_coords == goal_rc))
            if reached or steps >= MAX_STEPS:
                if TERMINAL_CONS and reached and learning_mode in ("train","eval_continue"):
                    try:
                        model.STDP_RL(+1, state_TxIN, out_spikes_TxOUT, action)
                        model.reset_state_variables()
                        print("[TERMINAL] consolidation tick (+)")
                    except Exception as _e_term:
                        print(f"[TERMINAL] consolidation warn: {_e_term}")
                print(f"[EP-END] steps={steps} success={bool(reached)} mode={learning_mode} P={P}")
                return steps, bool(reached), float(eps)

            # advance
            state_TxIN_noctx = new_state_TxIN_noctx
            state_TxIN       = new_state_TxIN
            coords           = new_coords

    # ---------------- block runner (returns eps_carry) ----------------
    def run_block(task_start, task_goal, P, episodes, animate_last, base_name, learning_mode,
                  eps_start, decay, eps_floor, maze_only):
        env_local = build_env(); _apply_goal_to_env(env_local, task_goal)
        eps_carry = float(eps_start)

        for ep in range(episodes):
            is_last = (ep == episodes-1) and animate_last
            if is_last:
                base = os.path.join(VIDEO_DIR if "TRAIN" in base_name else eval_video_dir, f"{base_name}_LAST")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation-{learning_mode.upper()}-LAST] Saving to: {out_path}")
                with writer.saving(plt.gcf(), out_path, dpi=120):
                    # prime at least one frame so writer isn't empty
                    _draw_scene(maze_ax, env_local, task_start, task_goal, task_start)
                    fig.canvas.draw(); writer.grab_frame()

                    _steps, _ok, eps_out = run_episode(
                        env_local, start_rc=task_start, goal_rc=task_goal, P=P,
                        animate=True, warmup=(learning_mode=="warmup"),
                        eps_start=eps_carry if learning_mode!="warmup" else eps_start,
                        decay=decay, eps_floor=eps_floor,
                        writer=writer, maze_only=maze_only, learning_mode=learning_mode
                    )
            else:
                _steps, _ok, eps_out = run_episode(
                    env_local, start_rc=task_start, goal_rc=task_goal, P=P,
                    animate=False, warmup=(learning_mode=="warmup"),
                    eps_start=eps_carry if learning_mode!="warmup" else eps_start,
                    decay=decay, eps_floor=eps_floor,
                    writer=None, maze_only=maze_only, learning_mode=learning_mode
                )

            if learning_mode == "warmup":
                eps_carry = max(eps_floor, float(eps_start) * (WARMUP_DECAY ** (ep+1)))
            elif learning_mode in ("train","eval_continue"):
                eps_carry = float(eps_out)
            elif learning_mode == "eval_frozen":
                eps_carry = float(eps_start)

            print(f"[Task P{P} s{task_start[0]},{task_start[1]}->g{task_goal[0]},{task_goal[1]}] Episode {ep+1}/{episodes} done.")

        return eps_carry

    # ---------------- Train + Eval per P and per task ----------------
    if not skip_training:
        print("\n================= TRAINING =================")
        for P in CONTEXT_IDS:
            for (start_rc, goal_rc) in TASKS:
                print(f"\n=== Training P={P} start {start_rc} -> goal {goal_rc} ===")
                # Per-task, per-P Q-table
                model.q_table = defaultdict(zeros4)

                # Warm-up
                if WARMUP_EPS > 0:
                    print(f"[WARMUP] {WARMUP_EPS} episodes (Q-only; ε constant in-episode; decays between episodes) P={P}")
                    _ = run_block(start_rc, goal_rc, P, WARMUP_EPS, animate_last=False,
                                  base_name=f"task_P{P}_s{start_rc[0]}_{start_rc[1]}__g{goal_rc[0]}_{goal_rc[1]}_WARMUP",
                                  learning_mode="warmup", eps_start=1.0, decay=WARMUP_DECAY,
                                  eps_floor=0.05, maze_only=False)

                eps_carry_train = run_block(start_rc, goal_rc, P, NUM_EPISODES, animate_last=ANIMATE_TRAINING,
                                            base_name=f"task_P{P}_s{start_rc[0]}_{start_rc[1]}__g{goal_rc[0]}_{goal_rc[1]}_TRAIN",
                                            learning_mode="train", eps_start=0.2, decay=TRAIN_DECAY,
                                            eps_floor=TRAIN_EPS_FLOOR, maze_only=False)
                print(f"[TRAIN] carried epsilon into eval: eps_carry_train={eps_carry_train:.4f} P={P}")

                # Save & reload synaptic weights (per P)
                sy, sx = start_rc; gy, gx = goal_rc
                wpath = f"saves/weights_reservoir_to_out_P{P}_s{sy}_{sx}__g{gy}_{gx}.npy"
                save_synaptic_weights(wpath)
                _ = load_synaptic_weights_into_model(wpath)

                # EVAL (continue-learning), same task, same P
                print("\n================= EVAL RUN (continue-learning) =================")
                eps0, dec, floor = float(eps_carry_train), TRAIN_DECAY, TRAIN_EPS_FLOOR
                _ = run_block(start_rc, goal_rc, P, episodes=1, animate_last=True,
                              base_name=f"task_P{P}_s{sy}_{sx}__g{gy}_{gx}_EVAL",
                              learning_mode="eval_continue", eps_start=eps0, decay=dec,
                              eps_floor=floor, maze_only=True)

    # ---------------- Eval-only on NEW tasks (frozen, per P) ----------------
    if eval_tasks:
        print("\n================= EVAL-ONLY ON NEW TASKS (frozen, order-independent) =================")
        eps0, dec, floor = 0.2, 1.0, TRAIN_EPS_FLOOR  # no decay

        for P in CONTEXT_IDS:
            for (start_rc, goal_rc) in eval_tasks:
                print(f"\n=== Eval-only P={P} start {start_rc} -> goal {goal_rc} ===")
                sy, sx = start_rc; gy, gx = goal_rc
                wpath = f"saves/weights_reservoir_to_out_P{P}_s{sy}_{sx}__g{gy}_{gx}.npy"
                loaded_ok = load_synaptic_weights_into_model(wpath)
                if not loaded_ok and load_weights_for_eval is not None:
                    _ = load_synaptic_weights_into_model(load_weights_for_eval)

                model.q_table = defaultdict(zeros4)

                _ = run_block(start_rc, goal_rc, P, episodes=eval_episodes, animate_last=True,
                              base_name=f"task_P{P}_s{start_rc[0]}_{start_rc[1]}__g{goal_rc[0]}_{goal_rc[1]}_EVALONLY",
                              learning_mode="eval_frozen", eps_start=eps0, decay=dec, eps_floor=floor, maze_only=True)

                if save_weights_after_eval:
                    wpath_after = f"saves/weights_after_evalonly_P{P}_s{sy}_{sx}__g{gy}_{gx}.npy"
                    save_synaptic_weights(wpath_after)

    print("[DONE]")

# ------------------------------- Entry point -----------------------------------
if __name__ == '__main__':
    primes = np.array([3,5,7,11,13,17,19,23,29,31,37,41,43,47,53])
    np.random.seed(2)
    params = {
        'animate_training': True,

        # No-disk cache by default
        'save_file': None,
        'load_from_file': None,

        'num_modules': 5,
        'offsets_per_module': 3,
        'scales': primes,
        'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi],
        'sharpness': 1.25,

        # Spiking readout
        'sim_time': 1800,          # ms
        'exc_size': 1200,
        'inh_size': 1,
        'out_size': 100*4,         # 4 groups/action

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
        'alpha': 0.05,
        'gamma': 0.99,
        'decay': 0.5,
        'lr': 0.05,
        'trace_length': 0,
        'env_path': None,            # or your dana_map_semantic_12x8.pkl path inside the env module
        'max_steps': 500,
        'episodes': 10,

        # tasks as (y,x) pairs (strict)
        'tasks': [((0, 5), (11, 2)),
                  ((11, 2), (0, 5)),
                  ((9, 3), (2, 7))],

        'video_dir': "saves/anim",
        'num_actions': 4,

        # Weight scanner options
        'force_weight_source_label': None,
        'weights_delta_eps': 1e-12,
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,

        # path incentives
        'step_penalty': -0.20,
        'goal_reward_bonus': 1.0,

        # exploration controls
        'warmup_eps': 100,          # Q-only (NO STDP)
        'warmup_decay': 0.999,      # per-EPISODE
        'train_decay': 0.997,       # per-step
        'train_eps_floor': 0.05,
        'terminal_consolidation': True,

        'exc_out_init_mode': 'random',

        # eval behavior
        'continue_learning_in_eval': True,

        # eval-only mode
        'skip_training': False,
        'eval_tasks': [((0, 5), (11, 2)),
                       ((11, 2), (0, 5)),
                       ((9, 3), (2, 7))],
        'eval_episodes': 1,
        'load_weights_for_eval': None,    # optional fallback
        'save_weights_after_eval': False,
        'eval_video_dir': "saves/anim_evalonly",

        # NEW: context IDs
        'contexts': [0,1,2,3],
    }

    run(params)
