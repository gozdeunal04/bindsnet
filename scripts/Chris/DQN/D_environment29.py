# v2D_environment_Pcontexts_bio.py
# (mentor-style: 4 context IDs, no maze flip, single file, + Biological Neuron Population)
# - Strict (y,x) for env.reset/step/agent; drawing is handled inside env.plot (which flips once).
# - 4 context IDs (P=0..3) by maze quadrants (computed from live width,height).
# - NEW: Biological neuron population appended to state (e.g., context neurons) to improve retention.
#        This adds tonic/Poisson-like spikes for the active quadrant (P), giving the agent a biological
#        context cue and reducing forgetting across tasks.
# - Per-context training prevents overwriting: weights are saved/loaded as P-scoped files.
# - Warmup (Q-only) → Train (Q+STDP) → Eval (continue-learning) → Eval-Frozen (no learning) for NEW tasks.
# - Never passes None to env.plot; first frame is always written to avoid empty-writer errors.
# - Dynamic axes ticks based on live maze size from the environment (no hard-coded 8x12).
# - Safe numpy↔torch guards for STDP_RL and motor spikes fabrication if model returns None.
#
# NOTE: Expects local modules:
#   - Grid_Cells.py        (GC_Population)
#   - Reservoir.py         (Reservoir)
#   - STDP_Q_Learning.py   (STDP_Q_Learning)
#   - D_environmentnew3_differentq.py (Maze_Environment, Grid_Cell_Maze_Environment)
#
# Coordinates: (y,x) everywhere for env logic. Only env.plot handles (x,y) internally for display.

from collections import defaultdict, deque as _dq
from itertools import count
import os, math, pickle as pkl
import numpy as np
import torch

# --- headless-friendly matplotlib ---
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

def _to_numpy(arr):
    if torch.is_tensor(arr):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)

def _to_time_neuron(spikes_2d, sim_time):
    S = _to_numpy(spikes_2d)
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
    ax.set_facecolor((1,1,1,0))
    for s in ax.spines.values():
        s.set_alpha(0.3)

def draw_reservoir_raster(ax, spikes_2d, sim_time, title):
    S = _to_time_neuron(spikes_2d, sim_time)
    tx, ny = np.nonzero(S.T > 0)
    ax.clear(); apply_transparent(ax)
    ax.scatter(tx, ny, s=0.8, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlim(0, int(sim_time))
    ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")
    ax.set_title(title)

def draw_empty_raster(ax, title):
    ax.clear(); apply_transparent(ax)
    ax.set_title(title); ax.set_xlabel("Time (ms)"); ax.set_ylabel("Neuron idx")

def _fabricate_out_spikes(T, out_size, num_actions, action):
    group = max(1, out_size // num_actions)
    a0, a1 = action * group, min(out_size, (action + 1) * group)
    fake = torch.zeros(T, out_size, dtype=torch.float32)
    fake[-1, a0:a1] = 1.0
    return fake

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

def set_xy_index_ticks(ax, width, height):
    # axes in (x,y) because env.plot draws in (x,y)
    ax.set_xlim(-0.5, width-0.5);  ax.set_xticks(np.arange(0,width,1));   ax.set_xticklabels([str(i) for i in range(width)])
    ax.set_ylim(height-0.5,-0.5);  ax.set_yticks(np.arange(0,height,1)); ax.set_yticklabels([str(i) for i in range(height)])
    ax.set_aspect("equal"); ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.tick_params(bottom=True, top=False, labelbottom=True, left=True, labelleft=True)
    ax.grid(True, which="major", linestyle=":", linewidth=0.4, alpha=0.35)

# -------------------- SAFE env.plot wrapper --------------------
def _safe_env_plot(ax, env_obj, agent_yx, q_table=None):
    """Calls env_obj.plot with a guaranteed (y,x) tuple. No None allowed."""
    if agent_yx is None:
        raise ValueError("agent_yx must be a (y,x) tuple here.")
    try:
        env_obj.plot(agent_yx, q_table=q_table, ax=ax, state_behavior=None)
    except TypeError:
        env_obj.plot(agent_yx, q_table=q_table, ax=ax)

def _draw_scene(ax, env_obj, start_yx, goal_yx, agent_yx, width, height):
    """start_yx, goal_yx, agent_yx are (y,x). env.plot flips once for (x,y) display."""
    ax.clear(); apply_transparent(ax)

    agent_safe = agent_yx if agent_yx is not None else start_yx
    _safe_env_plot(ax, env_obj, agent_safe, q_table=None)

    # Ticks & markers (env.plot already drew map in (x,y))
    set_xy_index_ticks(ax, width, height)
    sy, sx = start_yx; gy, gx = goal_yx
    ax.scatter([sx],[sy], s=110, marker="o", c="red",
               edgecolors="black", linewidths=0.8, zorder=6)     # start
    ax.scatter([gx],[gy], s=130, marker="o", c=GREEN,
               edgecolors="black", linewidths=0.8, zorder=7)     # goal

# -------------------- LIVE weights scan + auto-pick --------------------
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

def _is_2d_array(x):
    try:
        s = tuple(getattr(x,"shape",( )))
        return len(s)==2 and s[0]>0 and s[1]>0
    except Exception:
        return False

def _iter_weight_candidates(model, max_nodes=5000, max_depth=3):
    seen_ids=set(); q=_dq([(model,"model",0)]); nodes=0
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
        # direct array
        if _is_2d_array(obj):
            def _fetch(o=obj): return _safe_to_numpy(o)
            yield path,_fetch
        if depth>=max_depth:
            continue
        # .value
        if hasattr(obj,"value") and _is_2d_array(getattr(obj,"value")):
            def _fv(o=obj): return _safe_to_numpy(o.value)
            yield f"{path}.value", _fv
        # dict
        if isinstance(obj,dict):
            for k,v in list(obj.items())[:64]: _enqueue(v,f"{path}[{repr(k)}]",depth+1)
            continue
        # seq
        if isinstance(obj,(list,tuple)):
            for i,v in enumerate(list(obj)[:64]): _enqueue(v,f"{path}[{i}]",depth+1)
        # attrs
        if hasattr(obj,"__dict__"):
            for aname, aval in list(vars(obj).items())[:128]:
                _enqueue(aval,f"{path}.{aname}",depth+1)
                if hasattr(aval,"w") and _is_2d_array(getattr(aval,"w")):
                    def _fw(a=obj,n=aname): return _safe_to_numpy(getattr(getattr(a,n),"w"))
                    yield f"{path}.{n}.w", _fw

_PREFER = ("weights", "exc_out", "w_exc_out", "out_weight")
_DEPRIO = ("mask", "in_out_mask")

def _pref_rank(label: str):
    low = any(p in label for p in _PREFER)
    high= any(p in label for p in _DEPRIO)
    if low and not high: return 0
    if high and not low: return 2
    return 1

def build_weight_resolver(model, out_size, delta_eps=1e-12,
                          log_source_changes=True, force_label=None, debug_scan_on_start=True):
    if debug_scan_on_start:
        print("\\n[weights-scan] 2-D tensors under STDP_Q_Learning:")
        printed=set()
        for label, fetch in _iter_weight_candidates(model):
            if label in printed: continue
            printed.add(label)
            try:
                W0 = fetch(); shp = tuple(getattr(W0,"shape",()))
                print(f"  - {label:<60} shape={shp}")
            except Exception as e:
                print(f"  - {label:<60} (error: {e})")
        if not printed:
            print("  (no 2-D tensors found)")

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
                raise ValueError(f"forced label shape mismatch: {lbl}")
        raise KeyError(f"forced weight label not found: {lbl}")

    def get_live_W_dyn():
        # forced
        if force_label is not None and state.get("_forced_failed", False) is False:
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
                state["_forced_failed"] = True

        # auto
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
            except Exception:
                continue
        if not found_any: return None, False, None

        if best is None and state["selected"] is not None:
            label0,T0=state["selected"]
            try:
                # re-fetch selected
                for lbl, fetch in _iter_weight_candidates(model):
                    if lbl==label0:
                        W0 = fetch(); ok,Tf = _shape_flag(W0)
                        if ok:
                            if log_source_changes: print(f"WEIGHT SRC -> {label0} (transpose={Tf})")
                            return W0,Tf,label0
            except Exception:
                pass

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
    # ---- Unpack params ----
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
    TASKS             = parameters.get('tasks', [((0,5),(11,2))])
    NUM_ACTIONS       = parameters.get('num_actions',4)
    EXC_OUT_INIT_MODE = str(parameters.get('exc_out_init_mode','random')).lower()

    # === Biological population params ===
    BIO_CONF          = parameters.get('bio', {
        'size_per_context': 16,         # neurons per quadrant
        'rate_hz': 20.0,                # Poisson rate for active context
        'seed': 7,                      # reproducible
        'duty_cycle_ms': 10,            # min spacing for tonic pattern fallback
        'pattern': 'poisson'            # 'poisson' | 'tonic'
    })
    BIO_PER_CTX = int(BIO_CONF.get('size_per_context', 16))
    BIO_TOTAL   = 4 * BIO_PER_CTX

    # Exploration controls
    WARMUP_EPS        = int(parameters.get('warmup_eps', 10))    # Q-only episodes (no STDP)
    WARMUP_DECAY      = float(parameters.get('warmup_decay', 0.995))  # per-EPISODE decay (not per step)
    TRAIN_DECAY       = float(parameters.get('train_decay', 0.995))
    TRAIN_EPS_FLOOR   = float(parameters.get('train_eps_floor', 0.05))
    TERMINAL_CONS     = bool(parameters.get('terminal_consolidation', True))

    # Weight scan
    WEIGHTS_DELTA_EPS    = float(parameters.get('weights_delta_eps',1e-12))
    LOG_WEIGHT_SRC_CHG   = bool(parameters.get('log_weight_source_changes',True))
    FORCE_WEIGHT_LABEL   = parameters.get('force_weight_source_label', None)
    DEBUG_SCAN_START     = bool(parameters.get('debug_weight_scan_on_start',True))

    # Simple shaping
    STEP_PENALTY        = float(parameters.get('step_penalty', -0.20))
    GOAL_REWARD_BONUS   = float(parameters.get('goal_reward_bonus', 1.0))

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

    # --- Determine maze size from environment (DO NOT force 8x12) ---
    _probe_env = DanaMaze(width=8, height=12, trace_length=TRACE_LENGTH)  # size ignored if PKL used
    width, height = _probe_env.width, _probe_env.height   # (x,y) for drawing ticks only

    # ---------- Build spikes per location (precompute reservoir response) ----------
    def _build_reservoir_and_bio():
        print(f"[CACHE] Building reservoir + biological spikes in memory: EXC={EXC_SIZE}, INH={INH_SIZE}, BIO={BIO_TOTAL}, T={SIM_TIME} ...")
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)
        # GC activity over lattice (x,y) for drawing; env uses (y,x) so we index carefully
        gc_activity = np.zeros((width, height, gc_pop.n_cells))
        for x in range(width):
            for y in range(height):
                # pass (x,y) for grid-cell code; env itself will get (y,x) later
                gc_activity[x, y] = gc_pop.activity((x, y))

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
        # store in (x,y,T,channels) for drawing logic; env access will use (y,x)
        res_spike_trains = torch.zeros(width, height, SIM_T, EXC_SIZE + INH_SIZE)

        for x in range(width):
            for y in range(height):
                gc_xy = gc_spike_trains[x, y]  # (n_cells, SIM_TIME)
                input_mat = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                # shape fixing
                if exc_spikes.dim()==3 and exc_spikes.size(1)==1: exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim()==3 and inh_spikes.size(1)==1: inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim()==3 and exc_spikes.size(0)==1 and exc_spikes.size(1)==SIM_T:
                    exc_spikes = exc_spikes.squeeze(0); inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0)!=SIM_T and exc_spikes.size(1)==SIM_T:
                    exc_spikes = exc_spikes.transpose(0,1); inh_spikes = inh_spikes.transpose(0,1)

                exc_spikes = exc_spikes.to(torch.float32)
                inh_spikes = inh_spikes.to(torch.float32)
                res_spike_trains[x, y] = torch.cat((exc_spikes, inh_spikes), dim=-1)

        # ---------- Biological neuron population (Context neurons) ----------
        # For each location, we add BIO_TOTAL channels. Only the active context P fires.
        rng = np.random.RandomState(int(BIO_CONF.get('seed', 7)))
        rate_hz = float(BIO_CONF.get('rate_hz', 20.0))
        duty_ms = int(BIO_CONF.get('duty_cycle_ms', 10))
        use_poisson = (str(BIO_CONF.get('pattern', 'poisson')).lower() == 'poisson')

        def which_context(yx):
            y, x = yx
            ym, xm = height//2, width//2
            if y < ym and x < xm: return 0  # top-left
            if y < ym and x >= xm: return 1  # top-right
            if y >= ym and x < xm: return 2  # bottom-left
            return 3  # bottom-right

        bio_trains = torch.zeros(width, height, SIM_T, BIO_TOTAL, dtype=torch.float32)

        # Pre-generate spike masks per context neuron for reproducibility: different offsets
        # Build base pattern time indices once, re-use with circular shifts by neuron id.
        if use_poisson:
            # Poisson probabilities per ms
            p = min(1.0, rate_hz / 1000.0)
        else:
            # tonic pattern baseline
            tonic_step = max(1, duty_ms)

        for x in range(width):
            for y in range(height):
                P = which_context((y, x))
                # Active group range for this context
                g0 = P * BIO_PER_CTX
                g1 = g0 + BIO_PER_CTX

                # Generate spikes for active group's neurons
                if use_poisson:
                    # Each neuron has independent Poisson spikes with rate_hz
                    spikes = rng.rand(SIM_T, BIO_PER_CTX) < p
                    bio_trains[x, y, :, g0:g1] = torch.from_numpy(spikes.astype(np.float32))
                else:
                    # Tonic: evenly spaced spikes, each neuron phase-shifted
                    base = np.zeros((SIM_T, BIO_PER_CTX), dtype=np.float32)
                    for n in range(BIO_PER_CTX):
                        phase = (n * (tonic_step//2)) % max(1, tonic_step)
                        base[phase::tonic_step, n] = 1.0
                    bio_trains[x, y, :, g0:g1] = torch.from_numpy(base)

                # Other contexts stay silent at this location

        # Concatenate: [reservoir spikes | bio context spikes] along channel dim
        state_spike_trains = torch.cat([res_spike_trains, bio_trains], dim=-1)
        return state_spike_trains, gc_spike_trains

    # ---------- Cache handling (optional pickle avoided by default) ----------
    need_build = True
    state_spike_trains = None
    gc_spike_trains  = None

    if RES_CACHE is not None:
        cache_path = os.path.join("saves", str(RES_CACHE))
        if os.path.exists(cache_path):
            try:
                with open(cache_path, "rb") as f:
                    state_spike_trains = pkl.load(f)
                expected_ch = EXC_SIZE + INH_SIZE + BIO_TOTAL
                actual_T     = int(state_spike_trains.shape[2])
                actual_ch    = int(state_spike_trains.shape[-1])
                if (actual_ch == expected_ch) and (actual_T == SIM_TIME):
                    need_build = False
                    print(f"[CACHE] Loaded OK: {cache_path} (T={actual_T}, ch={actual_ch})")
                else:
                    print("[CACHE] Mismatch vs expected → rebuilding in memory.")
            except Exception as e:
                print(f"[CACHE] Load failed ({e}) → rebuilding in memory.")

    if need_build:
        state_spike_trains, gc_spike_trains = _build_reservoir_and_bio()
        if SAVE_FILE is not None:
            try:
                cache_save_path = os.path.join("saves", str(SAVE_FILE))
                with open(cache_save_path, "wb") as f:
                    pkl.dump(state_spike_trains, f)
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
                    _, gc_spike_trains = _build_reservoir_and_bio()
            except Exception:
                print("[CACHE] Failed to load GC cache → rebuilding GC in memory.")
                _, gc_spike_trains = _build_reservoir_and_bio()
        else:
            print("[CACHE] No GC cache → rebuilding GC in memory.")
            _, gc_spike_trains = _build_reservoir_and_bio()

    # --------------- Build model (STDP + Q-learning readout) ---------------
    IN_SIZE_MODEL = EXC_SIZE + INH_SIZE + BIO_TOTAL
    if EXC_OUT_INIT_MODE == 'zeros':
        w_exc_out_init = np.zeros((IN_SIZE_MODEL, OUT_SIZE), dtype=float)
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
        w_exc_out_init = generate_res_out_weights(IN_SIZE_MODEL, OUT_SIZE, SPARSITIES['exc_out'], RANGES['exc_out'])

    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE))
    model = STDP_Q_Learning(
        in_size=IN_SIZE_MODEL,                 # <-- increased by BIO_TOTAL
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

    # Weight resolver
    get_live_W_dyn = build_weight_resolver(
        model, OUT_SIZE,
        delta_eps=WEIGHTS_DELTA_EPS,
        log_source_changes=LOG_WEIGHT_SRC_CHG,
        force_label=FORCE_WEIGHT_LABEL,
        debug_scan_on_start=DEBUG_SCAN_START
    )

    # -------- animation figure --------
    def build_fig():
        fig = plt.figure(figsize=(12,6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3,4)
        weights_ax      = fig.add_subplot(gs[0,0])  # placeholder (unused here)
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
            width=width,
            height=height,
            in_spikes=state_spike_trains,   # [res | bio] indexed as [x,y]
            trace_length=TRACE_LENGTH,
            load_from=ENV_PATH,
        )

    def _apply_goal_to_env(env_obj, goal_yx):
        ok = False
        if hasattr(env_obj,"set_goal"):
            try:
                env_obj.set_goal(goal_yx); ok=True
            except Exception:
                pass
        if not ok:
            try:
                setattr(env_obj,"goal",goal_yx); ok=True
            except Exception:
                pass
        return ok

    # Quadrant/context helpers -------------------------------------------------
    def which_context(yx):
        """Return P in {0,1,2,3} by midpoint quadrants. yx = (y,x)."""
        y, x = yx
        ym, xm = height//2, width//2
        if y < ym and x < xm: return 0  # top-left
        if y < ym and x >= xm: return 1  # top-right
        if y >= ym and x < xm: return 2  # bottom-left
        return 3  # bottom-right

    # ---------------- save/load synaptic weights (PER-CONTEXT) ----------------
    def save_synaptic_weights(path):
        W, Tflag, lbl = get_live_W_dyn()
        if W is None:
            print("[SAVE] No weight matrix found to save.")
            return False
        Wn = np.asarray((W.T if Tflag else W), dtype=np.float32)
        np.save(path, Wn)
        print(f"[SAVE] Synaptic weights -> {path} (from {lbl}, transpose={Tflag})")
        return True

    def load_synaptic_weights_into_model(path):
        if not os.path.exists(path):
            print(f"[LOAD] Missing weights: {path}")
            return False
        Wload = np.load(path)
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

    # ---------------- episode runner (returns eps_out) ----------------
    def run_episode(env_local, start_yx, goal_yx, P, animate=False, warmup=False,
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
            state_t, coords_yx, _ = env_local.reset(start_coords=start_yx, goal_coords=goal_yx)
        except TypeError:
            state_t, coords_yx, _ = env_local.reset(start_coords=start_yx)

        # initial draw
        if animate:
            # ensure first frame exists
            _draw_scene(maze_ax, env_local, start_yx, goal_yx, coords_yx, width, height)
            if not maze_only:
                draw_reservoir_raster(res_spikes_ax, state_t, SIM_TIME, f"Reservoir+Bio Spikes (P={P})")
                draw_empty_raster(motor_spikes_ax, "Motor Spikes")
            if writer is not None:
                _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                fig.canvas.draw(); writer.grab_frame()

        print(f"[EP-START] P={P} mode={learning_mode} eps_start={eps_start:.4f} floor={eps_floor} decay={decay} warmup={warmup}")
        steps=0
        out_spikes=None
        eps = float(eps_start)

        for t in count():
            explore = (np.random.rand() < eps)

            try:
                action, out_spikes = model.select_action(state_t, SIM_TIME, explore)
            except Exception:
                action = np.random.randint(NUM_ACTIONS)
                out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)

            # Guarantee tensor types for STDP_RL; env state_t can be numpy or torch
            if not torch.is_tensor(state_t):
                state_t = torch.as_tensor(state_t, dtype=torch.float32)
            if out_spikes is None or not torch.is_tensor(out_spikes):
                out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)

            new_state_t, reward, terminated, new_coords_yx = env_local.step(action)
            steps += 1

            # Simple reward: small step cost; goal bonus at termination
            reward += STEP_PENALTY
            if terminated or (new_coords_yx == goal_yx):
                reward += GOAL_REWARD_BONUS

            # ---------- Learning ----------
            if learning_mode == "warmup":
                delta_Q = model.Q_Learning(coords_yx, action, reward, new_coords_yx)
            elif learning_mode in ("train","eval_continue"):
                delta_Q = model.Q_Learning(coords_yx, action, reward, new_coords_yx)
                model.STDP_RL(int(np.sign(delta_Q)), state_t, out_spikes, action)
                model.reset_state_variables()
                eps = max(eps_floor, eps * decay)
            elif learning_mode == "eval_frozen":
                # no updates
                pass

            # animate
            if animate:
                _draw_scene(maze_ax, env_local, start_yx, goal_yx, new_coords_yx, width, height)
                if not maze_only:
                    draw_reservoir_raster(res_spikes_ax, state_t, SIM_TIME, f"Reservoir+Bio Spikes (P={P})")
                    draw_reservoir_raster(motor_spikes_ax, out_spikes, SIM_TIME, "Motor Spikes")
                if writer is not None:
                    _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                    fig.canvas.draw(); writer.grab_frame()

            reached_goal = (terminated or (new_coords_yx == goal_yx))
            if reached_goal or steps >= MAX_STEPS:
                if TERMINAL_CONS and reached_goal and learning_mode in ("train","eval_continue"):
                    try:
                        model.STDP_RL(+1, state_t, out_spikes, action)
                        model.reset_state_variables()
                        print("[TERMINAL] consolidation tick (+)")
                    except Exception as _e_term:
                        print(f"[TERMINAL] consolidation warn: {_e_term}")
                print(f"[EP-END] steps={steps} success={bool(reached_goal)} mode={learning_mode} P={P}")
                return steps, bool(reached_goal), float(eps)

            state_t, coords_yx = new_state_t, new_coords_yx

    # ---------------- Helpers to run a block of episodes (returns eps_carry) ----------------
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
                    # prime at least one frame (start view) so writer is never empty
                    _draw_scene(maze_ax, env_local, task_start, task_goal, task_start, width, height)
                    fig.canvas.draw(); writer.grab_frame()
                    _steps, _ok, eps_out = run_episode(
                        env_local, start_yx=task_start, goal_yx=task_goal, P=P,
                        animate=True, warmup=(learning_mode=="warmup"),
                        eps_start=eps_carry if learning_mode!="warmup" else eps_start,  # keep constant in-episode
                        decay=decay, eps_floor=eps_floor,
                        writer=writer, maze_only=maze_only, learning_mode=learning_mode
                    )
            else:
                _steps, _ok, eps_out = run_episode(
                    env_local, start_yx=task_start, goal_yx=task_goal, P=P,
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

    # ---------------- Mentor-style: train across 4 contexts ----------------
    print("\\n================= TRAINING (by context P=0..3) =================")
    for (start_yx, goal_yx) in TASKS:
        # Determine P by the START location (mentor: context from quadrant)
        P = which_context(start_yx)

        print(f"\\n=== Training for P={P} start {start_yx} -> goal {goal_yx} ===")

        # fresh Q-table per task (small tabular memory; readout weights are the long-term memory)
        model.q_table = defaultdict(zeros4)

        # Warm-up (Q only) with constant in-episode epsilon; decays only between episodes
        if WARMUP_EPS > 0 and not skip_training:
            print(f"[WARMUP] {WARMUP_EPS} episodes (Q-only; ε constant in-episode; decays between episodes) P={P}")
            _ = run_block(start_yx, goal_yx, P, WARMUP_EPS, animate_last=False,
                          base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_WARMUP",
                          learning_mode="warmup", eps_start=1.0, decay=WARMUP_DECAY,
                          eps_floor=0.05, maze_only=False)

        if not skip_training:
            # TRAIN (Q+STDP)
            eps_carry_train = run_block(start_yx, goal_yx, P, NUM_EPISODES, animate_last=ANIMATE_TRAINING,
                                        base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_TRAIN",
                                        learning_mode="train", eps_start=0.2, decay=TRAIN_DECAY,
                                        eps_floor=TRAIN_EPS_FLOOR, maze_only=False)
            print(f"[TRAIN] carried epsilon into eval: eps_carry_train={eps_carry_train:.4f} P={P}")

            # Save & reload synaptic weights (prevents forgetting across subsequent tasks/contexts)
            sy, sx = start_yx; gy, gx = goal_yx
            wpath = f"saves/weights_reservoir_to_out_P{P}_s{sy}_{sx}__g{gy}_{gx}.npy"
            save_synaptic_weights(wpath)
            _ = load_synaptic_weights_into_model(wpath)

            # EVAL (continue-learning) on SAME task to consolidate
            print("\\n================= EVAL RUN (continue-learning) =================")
            eps0, dec, floor = float(eps_carry_train), TRAIN_DECAY, TRAIN_EPS_FLOOR
            _ = run_block(start_yx, goal_yx, P, episodes=1, animate_last=True,
                          base_name=f"task_P{P}_s{sy}_{sx}__g{gy}_{gx}_EVAL",
                          learning_mode="eval_continue", eps_start=eps0, decay=dec,
                          eps_floor=floor, maze_only=True)

    # ---------------- Eval-only with new tasks (FROZEN learning) ----------------
    if eval_tasks:
        print("\\n================= EVAL-ONLY ON NEW TASKS (frozen, order-independent) =================")
        eps0, dec, floor = 0.2, 1.0, TRAIN_EPS_FLOOR  # dec=1.0 => no decay

        for (start_yx, goal_yx) in eval_tasks:
            P = which_context(start_yx)
            print(f"\\n=== Eval-only (frozen) P={P} start {start_yx} -> goal {goal_yx} ===")

            sy, sx = start_yx; gy, gx = goal_yx
            wpath = f"saves/weights_reservoir_to_out_P{P}_s{sy}_{sx}__g{gy}_{gx}.npy"
            loaded_ok = load_synaptic_weights_into_model(wpath)
            if not loaded_ok and load_weights_for_eval is not None:
                _ = load_synaptic_weights_into_model(load_weights_for_eval)

            model.q_table = defaultdict(zeros4)

            _ = run_block(start_yx, goal_yx, P, episodes=eval_episodes, animate_last=True,
                          base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_EVALONLY",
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

        # Optional disk caches (set to filenames under ./saves or None)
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
        'env_path': 'dana_map_semantic_12x8v2.pkl',  # <-- set to your PKL (kept as-is; no size forcing)
        'max_steps': 500,
        'episodes': 10,

        # mentor's example tasks as (y,x) pairs — add your full set here
        'tasks': [
            ((0, 5), (11, 2)),
            ((11, 2), (0, 5)),
            ((9, 3), (2, 7)),
        ],

        'video_dir': "saves/anim",
        'num_actions': 4,

        # Weight scanner options
        'force_weight_source_label': None,
        'weights_delta_eps': 1e-12,
        'log_weight_source_changes': True,
        'debug_weight_scan_on_start': True,

        # simple shaping
        'step_penalty': -0.20,
        'goal_reward_bonus': 1.0,

        # exploration controls
        'warmup_eps': 10,          # Q-only (NO STDP)
        'warmup_decay': 0.995,     # per-EPISODE
        'train_decay': 0.995,      # per-step
        'train_eps_floor': 0.05,
        'terminal_consolidation': True,

        'exc_out_init_mode': 'random',

        # === Biological population config ===
        'bio': {
            'size_per_context': 16,   # neurons per quadrant; total added = 64
            'rate_hz': 20.0,          # Poisson rate when that quadrant is active
            'seed': 7,
            'duty_cycle_ms': 10,
            'pattern': 'poisson',     # 'poisson' or 'tonic'
        },

        # eval-only controls (frozen learning)
        'skip_training': False,
        'eval_tasks': [
            ((0, 5), (11, 2)),
            ((11, 2), (0, 5)),
            ((9, 3), (2, 7)),
        ],
        'eval_episodes': 1,
        'load_weights_for_eval': None,    # optional fallback
        'save_weights_after_eval': False,
        'eval_video_dir': "saves/anim_evalonly",
    }

    run(params)
