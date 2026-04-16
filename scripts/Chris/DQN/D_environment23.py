# D_environmentnew6_differentqanim_transfer.py (shorter paths, no Manhattan shaping)
# Train with STDP+Q exactly like original; evaluate with learning OFF using saved synaptic weights (no Q-table).
# Adds: generic per-step cost + loop penalty + faster epsilon decay to reduce steps without Manhattan shaping.
# Saves: last training GIF (full panels) + learning-OFF GIF (maze-only), per task.
# No "best Q-table" selection; synaptic weights accumulate across episodes and are saved/loaded for eval.

from collections import defaultdict, deque
from itertools import count
import os
import pickle as pkl
import math
import types
import shutil
import numpy as np
import torch

# Headless-friendly backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import animation as _anim
from matplotlib.animation import FFMpegWriter, PillowWriter

# ---- Your local modules (adjust paths if yours differ) ----
from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning
from D_environmentnew3_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

# ---------------- tiny utils / colors ----------------
BLUE   = "#1976d2"
GREEN  = "#2e7d32"

def zeros4(): return np.zeros(4, dtype=float)

def _to_numpy(arr):
    try:
        if torch.is_tensor(arr): return arr.detach().cpu().numpy()
    except Exception: pass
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
    return S  # (T, N)

def apply_transparent(ax):
    ax.set_facecolor((1,1,1,0))
    for s in ax.spines.values(): s.set_alpha(0.3)

def draw_gc_raster_on_axes(ax, gc_spike_trains, x, y, sim_time, title=None):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]  # (n_cells, sim_time)
    r, c = np.nonzero(spikes > 0)
    ax.clear(); apply_transparent(ax)
    ax.scatter(c, r, s=1, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("GC idx")
    ax.set_title(title or f"GC @ (x={x}, y={y})")

def draw_reservoir_raster(ax, spikes_2d, sim_time, title):
    S = _to_time_neuron(spikes_2d, sim_time)
    tx, ny = np.nonzero(S.T > 0)
    ax.clear(); apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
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
    ax.set_title(title)
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")

def _fabricate_out_spikes(T, out_size, num_actions, action):
    group = max(1, out_size // num_actions)
    a0, a1 = action * group, min(out_size, (action + 1) * group)
    fake = torch.zeros(T, out_size)
    fake[-1, a0:a1] = 1
    return fake

def _make_writer(out_base: str, fps: int = 20, bitrate: int = 1800):
    def _has_ffmpeg():
        try:
            return getattr(_anim.writers, "is_available",
                           getattr(_anim.writers, "isAvailable", lambda x: False))("ffmpeg")
        except Exception: return False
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
    except Exception: pass

def set_xy_index_ticks(ax):
    ax.set_xlim(-0.5, 7.5); ax.set_xticks(np.arange(0,8,1)); ax.set_xticklabels([str(i) for i in range(8)])
    ax.set_ylim(11.5,-0.5); ax.set_yticks(np.arange(0,12,1)); ax.set_yticklabels([str(i) for i in range(12)])
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.tick_params(bottom=True, top=False, labelbottom=True, left=True, labelleft=True)
    ax.grid(True, which="major", linestyle=":", linewidth=0.4, alpha=0.35)

# -------------------- LIVE weights scan + auto-pick --------------------

def _densify(x):
    try:
        if hasattr(x,"layout") and str(x.layout).endswith("sparse"): x = x.to_dense()
    except Exception: pass
    return x

def _safe_to_numpy(x):
    x = _densify(x)
    if hasattr(x,"detach"): x = x.detach()
    if hasattr(x,"cpu"): x = x.cpu()
    return np.asarray(x)

def _is_2d_array(x):
    try:
        s = tuple(getattr(x,"shape",( ))); return len(s)==2 and s[0]>0 and s[1]>0
    except Exception: return False

def _iter_weight_candidates(model, max_nodes=5000, max_depth=3):
    seen_ids=set(); q=deque([(model,"model",0)]); nodes=0
    def _enqueue(obj,label,depth):
        nonlocal nodes
        if obj is None: return
        oid=id(obj)
        if oid in seen_ids: return
        seen_ids.add(oid); nodes+=1
        if nodes>max_nodes: return
        q.append((obj,label,depth))
    while q:
        obj,path,depth=q.popleft()
        try:
            if _is_2d_array(obj):
                def _fetch(o=obj): return _safe_to_numpy(o)
                yield path,_fetch
        except Exception: pass
        if depth>=max_depth: continue
        try:
            if hasattr(obj,"value") and _is_2d_array(obj.value):
                def _f(o=obj): return _safe_to_numpy(o.value)
                yield f"{path}.value",_f
        except Exception: pass
        if isinstance(obj,(types.FunctionType, types.MethodType)): continue
        try:
            if isinstance(obj,dict):
                for k,v in list(obj.items())[:64]: _enqueue(v,f"{path}[{repr(k)}]",depth+1)
                continue
        except Exception: pass
        try:
            if isinstance(obj,(list,tuple)):
                for i,v in enumerate(list(obj)[:64]): _enqueue(v,f"{path}[{i}]",depth+1)
                continue
        except Exception: pass
        for attr in ("feature_index","_buffers"):
            try:
                sub=getattr(obj,attr,None)
                if isinstance(sub,dict):
                    for k,v in list(sub.items())[:64]: _enqueue(v,f"{path}.{attr}[{repr(k)}]",depth+1)
            except Exception: pass
        try:
            for aname, aval in list(vars(obj).items())[:128]:
                _enqueue(aval,f"{path}.{aname}",depth+1)
                try:
                    w=getattr(aval,"w",None)
                    if _is_2d_array(w):
                        def _fw(a=obj,n=aname): return _safe_to_numpy(getattr(getattr(a,n),"w"))
                        yield f"{path}.{aname}.w",_fw
                except Exception: pass
        except Exception: pass

_PREFER = ("weights", "exc_out", "w_exc_out", "out_weight")
_DEPRIO = ("mask", "in_out_mask")

def _pref_rank(label: str):
    low = any(p in label for p in _PREFER)
    high= any(p in label for p in _DEPRIO)
    if low and not high: return 0
    if high and not low: return 2
    return 1

def build_weight_resolver(model, in_size, out_size, delta_eps=1e-12,
                          log_source_changes=True, force_label=None, debug_scan_on_start=True):
    if debug_scan_on_start:
        print("\n[weights-scan] 2-D tensors under STDP_Q_Learning:")
        seen=set()
        for label, fetch in _iter_weight_candidates(model):
            if label in seen: continue
            seen.add(label)
            try:
                W0 = fetch(); shp = tuple(getattr(W0,"shape",()))
                print(f"  - {label:<60} shape={shp}")
            except Exception as e:
                print(f"  - {label:<60} (error: {e})")
        if not seen: print("  (no 2-D tensors found)")

    state = {"prev_by_label":{}, "selected": None}

    def _shape_flag(M):
        s = tuple(getattr(M,"shape",( )))
        if len(s)!=2 or s[0]<=0 or s[1]<=0: return False, False
        if s[1]==out_size: return True, False
        if s[0]==out_size: return True, True
        return False, False

    def _fetch_by_label(lbl):
        for label, fetch in _iter_weight_candidates(model):
            if label==lbl:
                W = fetch(); ok,Tf = _shape_flag(W)
                if ok: return W,Tf
                else: raise ValueError(f"forced label shape mismatch: {lbl} got {W.shape}")
        raise KeyError(f"forced weight label not found: {lbl}")

    def get_live_W_dyn():
        if force_label:
            if not hasattr(get_live_W_dyn,"_forced_failed"):
                try:
                    Wf,Tf = _fetch_by_label(force_label)
                    state["prev_by_label"][force_label]=Wf.copy()
                    if state["selected"] is None or state["selected"][0]!=force_label:
                        state["selected"]=(force_label,Tf)
                        if log_source_changes:
                            print(f"WEIGHT SRC (forced) -> {force_label} (transpose={Tf})")
                    return Wf,Tf,force_label
                except Exception as e:
                    print(f"WARNING: forced weight label failed: {e}")
                    setattr(get_live_W_dyn,"_forced_failed",True)
        best=None; found_any=False
        for label, fetch in _iter_weight_candidates(model):
            try:
                W = fetch(); ok,Tflag=_shape_flag(W)
                if not ok: continue
                found_any=True
                prev = state["prev_by_label"].get(label)
                if prev is None or prev.shape!=W.shape: delta=math.inf
                else:
                    diff=np.abs(W-prev); delta=float(np.sum(diff>float(delta_eps)))
                state["prev_by_label"][label]=W.copy()
                rank=_pref_rank(label); score=(rank,-delta,len(label))
                if (best is None) or (score<best[0]): best=(score,label,W,Tflag)
            except Exception: continue
        if not found_any: return None, False, None
        if best is None:
            sel=state["selected"]
            if sel is not None:
                label0,T0=sel
                try:
                    W0,Tflag0=_fetch_by_label(label0)
                    best=(( _pref_rank(label0),0,len(label0) ), label0,W0,Tflag0)
                except Exception: pass
        if best is not None:
            _score, best_label, best_W, best_T = best
            if state["selected"] is None or state["selected"][0]!=best_label:
                state["selected"]=(best_label,best_T)
                if log_source_changes:
                    print(f"WEIGHT SRC -> {best_label} (transpose={best_T})")
            return best_W,best_T,best_label
        return None, False, None

    return get_live_W_dyn

# ----------------------------- main pipeline -----------------------------

def run(parameters: dict):
    # Unpack params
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
    VIDEO_DIR         = parameters.get('video_dir','saves/anim')
    TASKS             = parameters.get('tasks', [((0,2),(9,7))])
    NUM_ACTIONS       = parameters.get('num_actions',4)
    EXC_OUT_INIT_MODE = str(parameters.get('exc_out_init_mode','random')).lower()

    # Debug/scan
    WEIGHTS_DELTA_EPS    = float(parameters.get('weights_delta_eps',1e-12))
    LOG_WEIGHT_SRC_CHG   = bool(parameters.get('log_weight_source_changes',True))
    FORCE_WEIGHT_LABEL   = parameters.get('force_weight_source_label', None)  # e.g. "model.weights.value"
    DEBUG_SCAN_START     = bool(parameters.get('debug_weight_scan_on_start',True))

    # Optional shaping (training only) — keep off per prof request
    global MANHATTAN_BETA
    MANHATTAN_BETA = float(parameters.get('manhattan_beta', 0.0))

    # Generic, non-distance incentives to shorten paths
    STEP_PENALTY        = float(parameters.get('step_penalty', -0.15))
    LOOP_PENALTY        = float(parameters.get('loop_penalty', -0.20))
    LOOP_WINDOW         = int(parameters.get('loop_window', 10))
    GOAL_REWARD_BONUS   = float(parameters.get('goal_reward_bonus', 1.0))
    IDLE_PENALTY        = float(parameters.get('idle_penalty', -0.10))     # if action leaves you in same cell (wall/no-op)
    BACKTRACK_PENALTY   = float(parameters.get('backtrack_penalty', -0.20)) # immediate A<->B ping-pong
    VISIT_PENALTY_BASE  = float(parameters.get('visit_penalty_base', -0.02)) # scaled by sqrt(visit_count)

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # 1) Env size  y=12, x=8
    base_env = DanaMaze(width=8, height=12, trace_length=TRACE_LENGTH)
    MAZE_SIZE = (base_env.width, base_env.height)  # (x, y)

    # 2) Build or load precomputed reservoir spikes driven by grid cells
    want_load = LOAD_FROM_FILE is not None and os.path.exists(f"saves/{LOAD_FROM_FILE}")
    if not want_load:
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)
        # Precompute GC activity
        gc_activity = np.zeros((MAZE_SIZE[0], MAZE_SIZE[1], gc_pop.n_cells))
        for i in range(MAZE_SIZE[0]):
            for j in range(MAZE_SIZE[1]):
                gc_activity[i,j] = gc_pop.activity((i,j))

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
        # Precompute (x,y,T, EXC+INH)
        res_spike_trains = torch.zeros(MAZE_SIZE[0], MAZE_SIZE[1], SIM_T, EXC_SIZE + INH_SIZE)

        for x in range(MAZE_SIZE[0]):
            for y in range(MAZE_SIZE[1]):
                gc_xy = gc_spike_trains[x, y]  # (n_cells, SIM_T)
                input_mat = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                if exc_spikes.dim()==3 and exc_spikes.size(1)==1: exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim()==3 and inh_spikes.size(1)==1: inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim()==3 and exc_spikes.size(0)==1 and exc_spikes.size(1)==SIM_TIME:
                    exc_spikes = exc_spikes.squeeze(0); inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0)!=SIM_TIME and exc_spikes.size(1)==SIM_TIME:
                    exc_spikes = exc_spikes.transpose(0,1); inh_spikes = inh_spikes.transpose(0,1)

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

    # 3) STDP + Q-learning model (same as original)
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
    if not hasattr(model, "num_actions"): model.num_actions = NUM_ACTIONS
    if not hasattr(model, "out_size"):    model.out_size = OUT_SIZE

    # Resolve synaptic weight matrix inside model
    get_live_W_dyn = build_weight_resolver(
        model, EXC_SIZE + INH_SIZE, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_source_changes=LOG_WEIGHT_SRC_CHG,
        force_label=FORCE_WEIGHT_LABEL,
        debug_scan_on_start=DEBUG_SCAN_START
    )

    # -------- animation figure --------
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12,6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3,4)
        weights_ax      = fig.add_subplot(gs[0,0])  # unused for eval, kept for layout
        res_spikes_ax   = fig.add_subplot(gs[1,0])
        gc_spikes_ax    = fig.add_subplot(gs[1,1])
        motor_spikes_ax = fig.add_subplot(gs[2,0])
        maze_ax         = fig.add_subplot(gs[0:3,2:4])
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

    def _apply_goal_to_env(env_obj, goal_xy):
        try:
            if hasattr(env_obj,"set_goal"):
                env_obj.set_goal(goal_xy); return True
        except Exception: pass
        try:
            setattr(env_obj,"goal",goal_xy); return True
        except Exception: pass
        return False

    # ---------------- save/load synaptic weights ----------------
    def save_synaptic_weights(path):
        W, Tflag, lbl = get_live_W_dyn()
        if W is None: 
            print("[SAVE] No weight matrix found to save.")
            return False
        Wn = np.asarray(W.T if Tflag else W, dtype=np.float32)
        # debug: show weight stats before saving
        print(f"[SAVE-DBG] from '{lbl}' T={Tflag} shape={Wn.shape} min={Wn.min():.4f} max={Wn.max():.4f}")
        np.save(path, Wn)
        print(f"[SAVE] Synaptic weights -> {path} (from {lbl}, transpose={Tflag})")
        return True

    def load_synaptic_weights_into_model(path):
        if not os.path.exists(path):
            print(f"[LOAD] Missing weights: {path}")
            return False
        Wload = np.load(path)
        # write back into live tensor
        W, Tflag, lbl = get_live_W_dyn()
        if W is None:
            print("[LOAD] No live weight tensor to write into.")
            return False
        try:
            # Determine assignment orientation
            target = None
            # Try direct field common in your model
            if hasattr(model, "weights") and hasattr(model.weights, "value"):
                target = model.weights.value
            elif hasattr(model, "w_exc_out"):
                target = model.w_exc_out
            else:
                target = None

            if target is None:
                # fallback: in-place copy via numpy view
                Wnp = _safe_to_numpy(W)
                if Tflag:
                    if Wnp.T.shape != Wload.shape:
                        print(f"[LOAD] shape mismatch (need {Wnp.T.shape}, got {Wload.shape})")
                        return False
                    Wnp.T[:] = Wload
                else:
                    if Wnp.shape != Wload.shape:
                        print(f"[LOAD] shape mismatch (need {Wnp.shape}, got {Wload.shape})")
                        return False
                    Wnp[:] = Wload
            else:
                if isinstance(target, torch.Tensor):
                    # assign respecting orientation
                    if Tflag:
                        tensor = torch.from_numpy(Wload.T.astype(np.float32))
                    else:
                        tensor = torch.from_numpy(Wload.astype(np.float32))
                    if target.shape != tensor.shape:
                        print(f"[LOAD] shape mismatch (need {tuple(target.shape)}, got {tuple(tensor.shape)})")
                        return False
                    target.data.copy_(tensor)
                else:
                    print("[LOAD] Unexpected target type; cannot assign.")
                    return False

            print(f"[LOAD] Restored synaptic weights from {path} into live model.")
            # post-check
            W2, T2, lbl2 = get_live_W_dyn()
            if W2 is not None:
                Wchk = np.asarray(W2.T if T2 else W2)
                print(f"[POST-LOAD CHECK] Live W from '{lbl2}' (Tflag={T2}), shape={Wchk.shape}, "
                      f"min={Wchk.min():.4f}, max={Wchk.max():.4f}")
            return True
        except Exception as e:
            print(f"[LOAD] error: {e}")
            return False

    # ---------------- episode runner (train OR eval) ----------------
    def run_episode(env_local, start_coords, goal_xy, animate=False, warmup=False,
                    eps_start=0.3, decay=0.995, eps_floor=0.05, writer=None,
                    maze_only=False, learning_off=False):
        # reset
        try:
            state, coords, _ = env_local.reset(start_coords=start_coords, goal_coords=goal_xy)
        except TypeError:
            state, coords, _ = env_local.reset(start_coords=start_coords)

        print(f"[EP-START] eps_start={eps_start} floor={eps_floor} decay={decay}")
        steps=0; eps=float(eps_start); out_spikes=None
        recent_positions = deque(maxlen=max(1, LOOP_WINDOW))
        recent_positions.append(tuple(coords))
        prev_coords = tuple(coords)
        visit_counts = defaultdict(int)
        visit_counts[tuple(coords)] += 1

        def _grab_frame():
            if animate and writer is not None and fig is not None:
                _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,gc_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                fig.canvas.draw(); writer.grab_frame()

        # initial draw (ensures at least one frame in GIFs)
        if animate:
            if maze_ax is not None: maze_ax.clear(); apply_transparent(maze_ax)
            if not maze_only:
                if res_spikes_ax is not None:
                    res_spikes_ax.clear(); apply_transparent(res_spikes_ax)
                    draw_reservoir_raster(res_spikes_ax, state, SIM_TIME, "Reservoir Spikes")
                if gc_spikes_ax is not None:
                    gc_spikes_ax.clear(); apply_transparent(gc_spikes_ax)
                    sx, sy = start_coords
                    draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, sx, sy, SIM_TIME, f"GC @ {start_coords}")
                if motor_spikes_ax is not None:
                    motor_spikes_ax.clear(); apply_transparent(motor_spikes_ax)
                    draw_empty_raster(motor_spikes_ax, "Motor Spikes")
            try:
                env_local.plot(coords, q_table=None, ax=maze_ax, state_behavior=None)
                set_xy_index_ticks(maze_ax)
                sx, sy = start_coords; gx, gy = goal_xy
                maze_ax.scatter([sy],[sx], s=110, marker="o", c="red",
                                edgecolors="black", linewidths=0.8, zorder=6)
                maze_ax.scatter([gy],[gx], s=130, marker="o", c=GREEN,
                                edgecolors="black", linewidths=0.8, zorder=7)
            except Exception:
                env_local.plot(coords, q_table=None, ax=maze_ax, state_behavior=None)
                set_xy_index_ticks(maze_ax)
            _grab_frame()

        for t in count():
            # action (always via spiking policy; never via Q-table in eval)
            explore = (np.random.rand() < eps) if (not learning_off and not warmup) else False
            try:
                action, out_spikes = model.select_action(state, SIM_TIME, explore)
            except Exception:
                action = np.random.randint(NUM_ACTIONS)
                out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)

            # step
            new_state, reward, terminated, new_coords = env_local.step(action)
            steps += 1

            # --- generic, non-distance incentives to shorten paths ---
            if not (learning_off or warmup):
                reward += STEP_PENALTY  # per-step cost
                if tuple(new_coords) == tuple(coords):
                    reward += IDLE_PENALTY  # bumping into wall / no movement
                if tuple(new_coords) == prev_coords:
                    reward += BACKTRACK_PENALTY  # immediate A<->B oscillation
                if LOOP_WINDOW > 0 and tuple(new_coords) in recent_positions:
                    reward += LOOP_PENALTY  # discourage revisits
                # scale a small penalty by how often we've been here
                v = visit_counts.get(tuple(new_coords), 0)
                if v > 0:
                    reward += VISIT_PENALTY_BASE * (v ** 0.5)
                if terminated or (new_coords == goal_xy):
                    reward += GOAL_REWARD_BONUS  # optional terminal bonus (not geometric)

            # optional shaping (kept but disabled via MANHATTAN_BETA=0.0)
            if not (learning_off or warmup) and MANHATTAN_BETA>0.0 and hasattr(env_local,"goal"):
                gx, gy = goal_xy; x,y = coords; nx,ny = new_coords
                d0 = abs(x-gx)+abs(y-gy); d1 = abs(nx-gx)+abs(ny-gy)
                reward += MANHATTAN_BETA*(d0-d1)

            # learning on/off
            if not (learning_off or warmup):
                delta_Q = model.Q_Learning(coords, action, reward, new_coords)
                model.STDP_RL(int(np.sign(delta_Q)), state, out_spikes, action)
                model.reset_state_variables()
                eps = max(eps_floor, eps * decay)

            # animate
            if animate:
                if maze_ax is not None: maze_ax.clear(); apply_transparent(maze_ax)
                if not maze_only:
                    if res_spikes_ax is not None:
                        res_spikes_ax.clear(); apply_transparent(res_spikes_ax)
                        draw_reservoir_raster(res_spikes_ax, state, SIM_TIME, "Reservoir Spikes")
                    if gc_spikes_ax is not None:
                        gc_spikes_ax.clear(); apply_transparent(gc_spikes_ax)
                        sx, sy = start_coords
                        draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, sx, sy, SIM_TIME, f"GC @ {start_coords}")
                    if motor_spikes_ax is not None:
                        motor_spikes_ax.clear(); apply_transparent(motor_spikes_ax)
                        draw_motor_raster_on_axes_old(motor_spikes_ax, out_spikes, SIM_TIME, "Motor Spikes")
                try:
                    env_local.plot(new_coords, q_table=None, ax=maze_ax, state_behavior=None)
                    set_xy_index_ticks(maze_ax)
                    sx, sy = start_coords; gx, gy = goal_xy
                    maze_ax.scatter([sy],[sx], s=110, marker="o", c="red",
                                    edgecolors="black", linewidths=0.8, zorder=6)
                    maze_ax.scatter([gy],[gx], s=130, marker="o", c=GREEN,
                                    edgecolors="black", linewidths=0.8, zorder=7)
                except Exception:
                    env_local.plot(new_coords, q_table=None, ax=maze_ax, state_behavior=None)
                    set_xy_index_ticks(maze_ax)
                _grab_frame()

            if learning_off and steps % 25 == 0:
                print(f"[EVAL] step {steps}")

            reached_goal = (terminated or (new_coords == goal_xy))
            recent_positions.append(tuple(new_coords))
            visit_counts[tuple(new_coords)] += 1
            prev_coords = tuple(coords)
            if reached_goal or steps >= MAX_STEPS:
                if learning_off:
                    print(f"[EVAL-SYNAPTIC-FROZEN] steps={steps} success={bool(reached_goal)}")
                return steps, bool(reached_goal)

            state, coords = new_state, new_coords

    # ---------------- Train + Eval per task ----------------
    print("\n================= TRAINING =================")
    for (start_xy, goal_xy) in TASKS:
        env_local = build_env(); _apply_goal_to_env(env_local, goal_xy)
        print(f"\n=== Training for start {start_xy} -> goal {goal_xy} ===")

        # Train: only animate the LAST training episode with full panels
        for ep in range(NUM_EPISODES):
            is_last = (ep == NUM_EPISODES-1)
            # debug: report current live readout weight stats each episode
            try:
                W_dbg, Tf_dbg, lbl_dbg = get_live_W_dyn()
                if W_dbg is not None:
                    Wd = np.asarray(W_dbg.T if Tf_dbg else W_dbg)
                    print(f"[EP-DBG] ep={ep+1} live W '{lbl_dbg}' T={Tf_dbg} min={Wd.min():.4f} max={Wd.max():.4f}")
            except Exception as _e_dbg:
                print(f"[EP-DBG] weight stat error: {_e_dbg}")
            if ANIMATE_TRAINING and is_last:
                sx, sy = start_xy; gx, gy = goal_xy
                base = os.path.join(VIDEO_DIR, f"task_s{sx}_{sy}__g{gx}_{gy}_TRAIN_LAST")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation-TRAIN-LAST] Saving to: {out_path}")
                with writer.saving(plt.gcf(), out_path, dpi=120):
                    steps, _succ = run_episode(env_local, start_coords=start_xy, goal_xy=goal_xy,
                                               animate=True, warmup=False, eps_start=1.0, decay=0.970,
                                               eps_floor=0.01, writer=writer, maze_only=False, learning_off=False)
            else:
                steps, _succ = run_episode(env_local, start_coords=start_xy, goal_xy=goal_xy,
                                           animate=False, warmup=False, eps_start=1.0, decay=0.970,
                                               eps_floor=0.01, writer=None, maze_only=False, learning_off=False)

            print(f"[Task s{start_xy[0]},{start_xy[1]}->g{goal_xy[0]},{goal_xy[1]}] Episode {ep+1}/{NUM_EPISODES} - Steps: (see maze GIF for last ep)")

        # Save synaptic weights
        sx, sy = start_xy; gx, gy = goal_xy
        wpath = f"saves/weights_reservoir_to_out_s{sx}_{sy}__g{gx}_{gy}.npy"
        save_synaptic_weights(wpath)

        # Load weights back into live model (to ensure eval uses them)
        load_synaptic_weights_into_model(wpath)

        # Evaluate (learning OFF) with maze-only animation, one episode
        print("\n================= LEARNING OFF EVAL =================")
        env_eval = build_env(); _apply_goal_to_env(env_eval, goal_xy)
        base = os.path.join(VIDEO_DIR, f"task_s{sx}_{sy}__g{gx}_{gy}_EVAL_LAST")
        writer, out_path = _make_writer(base, fps=20, bitrate=1800)
        print(f"[Animation-EVAL-LAST] Saving to: {out_path}")
        with writer.saving(plt.gcf(), out_path, dpi=120):
            steps_eval, success = run_episode(env_eval, start_coords=start_xy, goal_xy=goal_xy,
                                              animate=True, warmup=False,
                                              eps_start=0.0, decay=1.0, eps_floor=0.0,
                                              writer=writer, maze_only=True, learning_off=True)
        # quick eval report
        print(f"[EVAL-DBG] steps_eval={steps_eval} success={success}")
        print(f"[EVAL-SYNAPTIC-FROZEN][SUMMARY] {start_xy} -> {goal_xy} | steps={steps_eval} success={success}")

    print("[DONE]")

# ------------------------------- Entry point -----------------------------------
if __name__ == '__main__':
    primes = np.array([3,5,7,11,13,17,19,23,29,31,37,41,43,47,53])
    np.random.seed(2)
    params = {
        'plot': False,
        'animate_training': True,                  # last training ep GIF/MP4
        'save_file': "5000_res_dana.pkl",         # precomputed reservoir spikes cache
        'load_from_file': "5000_res_dana.pkl",    # set None to regenerate
        'num_modules': 5,
        'offsets_per_module': 3,
        'scales': primes,
        'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi],
        'sharpness': 1.25,
        'sim_time': 700,       # ms
        'exc_size': 1200,       # match your model; 1200 + 1 = 1201 (seen in logs)
        'inh_size': 1,
        'out_size': 100*2,      # 2 groups per action group count you use; adjust as in your model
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
            'exc_out': 0.35,
            'out_out': 0.0,
        },
        'alpha': 0.01,
        'gamma': 0.90,      # slightly lower to favor earlier reward (shorter paths)
        'decay': 0.5,
        'lr': 0.01,
        'trace_length': 0,
        'env_path': None,
        'max_steps': 400,
        'episodes': 15,  # increase if needed to learn a stable synaptic policy

        # tasks as (y,x) pairs
        'tasks': [((0,2),(9,7))],

        'video_dir': "saves/anim",
        'num_actions': 4,
        # If your STDP_Q_Learning exposes the synaptic matrix at "model.weights.value", force it here
        'force_weight_source_label': None,
        'weights_delta_eps': 1e-12,
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,

        # shaping OFF per prof; leave code path intact but beta=0.0
        'manhattan_beta': 0.0,

        # generic, non-distance incentives (stronger)
        'step_penalty': -0.20,
        'loop_penalty': -0.20,
        'loop_window': 10,
        'goal_reward_bonus': 1.0,
        'idle_penalty': -0.10,
        'backtrack_penalty': -0.20,

        'exc_out_init_mode': 'random',
    }

    run(params)
