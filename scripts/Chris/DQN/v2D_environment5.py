# v2D_environment_no_flip_P4.py
# (see previous cell for header comments)

from collections import defaultdict, deque
from itertools import count
import os, math, pickle as pkl
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib import animation as _anim
from matplotlib.animation import FFMpegWriter, PillowWriter

from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning
from D_environmentnew3_differentq import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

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

def _ensure_tensor(x, dtype=torch.float32):
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.to(dtype)
    return torch.as_tensor(x, dtype=dtype)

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
    fake = torch.zeros(T, out_size)
    fake[-1, a0:a1] = 1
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

def _safe_env_plot(ax, env_obj, agent_yx, q_table=None):
    if agent_yx is None:
        raise ValueError("agent_yx must be (y,x).")
    try:
        env_obj.plot(agent_yx, q_table=q_table, ax=ax, state_behavior=None)
    except TypeError:
        env_obj.plot(agent_yx, q_table=q_table, ax=ax)

def _draw_scene(ax, env_obj, start_yx, goal_yx, agent_yx):
    ax.clear(); apply_transparent(ax)
    agent_safe = agent_yx if agent_yx is not None else start_yx
    _safe_env_plot(ax, env_obj, agent_safe, q_table=None)
    sy, sx = start_yx; gy, gx = goal_yx
    ax.scatter([sx],[sy], s=110, marker="o", c="red",
               edgecolors="black", linewidths=0.8, zorder=6)
    ax.scatter([gx],[gy], s=130, marker="o", c=GREEN,
               edgecolors="black", linewidths=0.8, zorder=7)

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
        if _is_2d_array(obj):
            def _fetch(o=obj): return _safe_to_numpy(o)
            yield path,_fetch
        if depth>=max_depth: continue
        if hasattr(obj,"value") and _is_2d_array(getattr(obj,"value")):
            def _fv(o=obj): return _safe_to_numpy(o.value)
            yield f"{path}.value", _fv
        if isinstance(obj,dict):
            for k,v in list(obj.items())[:64]: _enqueue(v,f"{path}[{repr(k)}]",depth+1)
            continue
        if isinstance(obj,(list,tuple)):
            for i,v in enumerate(list(obj)[:64]): _enqueue(v,f"{path}[{i}]",depth+1)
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
        print("\n[weights-scan] 2-D tensors under STDP_Q_Learning:")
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

        if best is not None:
            _score, best_label, best_W, best_T = best
            if state["selected"] is None or state["selected"][0]!=best_label:
                state["selected"]=(best_label,best_T)
                if log_source_changes:
                    print(f"WEIGHT SRC -> {best_label} (transpose={best_T})")
            return best_W,best_T,best_label

        return None, False, None

    return get_live_W_dyn

def run(parameters: dict):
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

    WARMUP_EPS        = int(parameters.get('warmup_eps', 10))
    WARMUP_DECAY      = float(parameters.get('warmup_decay', 0.995))
    TRAIN_DECAY       = float(parameters.get('train_decay', 0.995))
    TRAIN_EPS_FLOOR   = float(parameters.get('train_eps_floor', 0.05))
    TERMINAL_CONS     = bool(parameters.get('terminal_consolidation', True))

    STEP_PENALTY        = float(parameters.get('step_penalty', -0.20))
    GOAL_REWARD_BONUS   = float(parameters.get('goal_reward_bonus', 1.0))

    continue_learning_in_eval = bool(parameters.get('continue_learning_in_eval', True))

    skip_training          = bool(parameters.get('skip_training', False))
    eval_tasks             = parameters.get('eval_tasks', [])
    eval_episodes          = int(parameters.get('eval_episodes', 1))
    load_weights_for_eval  = parameters.get('load_weights_for_eval', None)
    save_weights_after_eval= bool(parameters.get('save_weights_after_eval', False))
    eval_video_dir         = parameters.get('eval_video_dir', VIDEO_DIR)

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)
    os.makedirs(eval_video_dir, exist_ok=True)

    RES_CACHE = LOAD_FILE_ARG if LOAD_FILE_ARG else None
    SAVE_FILE = SAVE_FILE_ARG if SAVE_FILE_ARG else None

    base_env = DanaMaze(trace_length=TRACE_LENGTH)
    MAZE_W, MAZE_H = base_env.width, base_env.height
    print(f"[ENV] Using maze size from env: width={MAZE_W}, height={MAZE_H}")

    def _build_reservoir():
        print(f"[CACHE] Building reservoir spikes in memory: EXC={EXC_SIZE}, INH={INH_SIZE}, T={SIM_TIME} ...")
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)

        gc_activity = np.zeros((MAZE_W, MAZE_H, gc_pop.n_cells))
        for x in range(MAZE_W):
            for y in range(MAZE_H):
                gc_activity[x, y] = gc_pop.activity((x, y))

        def spike_train_generator(gc_activity: np.array, sim_time, max_firing_rates):
            time_denominator = 1000
            x_range, y_range, n_cells = gc_activity.shape
            spike_trains = np.zeros((*gc_activity.shape, sim_time))
            for x in range(x_range):
                for y in range(y_range):
                    for k in range(n_cells):
                        activity = gc_activity[x, y, k]
                        max_freq = max_firing_rates[k]
                        spike_rate = activity * max_freq / time_denominator
                        if spike_rate > 0:
                            step = max(1, int(1 / spike_rate))
                            spike_trains[x, y, k, ::step] = 1
            return spike_trains

        gc_spike_trains = spike_train_generator(gc_activity, sim_time=SIM_TIME, max_firing_rates=gc_pop.max_firing_rates)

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
        res_spike_trains = torch.zeros(MAZE_W, MAZE_H, SIM_T, EXC_SIZE + INH_SIZE)

        for x in range(MAZE_W):
            for y in range(MAZE_H):
                gc_xy = gc_spike_trains[x, y]
                input_mat = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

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
                print(f"[CACHE] Saved: {cache_save_path}")
            except OSError as e:
                print(f"[CACHE] Save skipped (disk error: {e}). Running from memory.")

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

    get_live_W_dyn = build_weight_resolver(
        model, OUT_SIZE,
        delta_eps=1e-12,
        log_source_changes=True,
        force_label=None,
        debug_scan_on_start=True
    )

    def build_fig():
        fig = plt.figure(figsize=(12,6))
        fig.patch.set_alpha(0.0)
        gs = gridspec.GridSpec(3,4)
        weights_ax      = fig.add_subplot(gs[0,0])
        res_spikes_ax   = fig.add_subplot(gs[1,0])
        motor_spikes_ax = fig.add_subplot(gs[2,0])
        maze_ax         = fig.add_subplot(gs[0:3,2:4])
        for ax in (weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax):
            apply_transparent(ax)
        return fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax

    fig = weights_ax = res_spikes_ax = motor_spikes_ax = maze_ax = None
    if ANIMATE_TRAINING:
        fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax = build_fig()

    def build_env(in_spikes_tensor):
        return Grid_Cell_Maze_Environment(
            width=MAZE_W,
            height=MAZE_H,
            in_spikes=in_spikes_tensor,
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

    def context_id_from_start(start_yx):
        sy, sx = start_yx
        mid_y = base_env.height // 2
        mid_x = base_env.width  // 2
        if sy < mid_y and sx < mid_x:   return 0
        if sy < mid_y and sx >= mid_x:  return 1
        if sy >= mid_y and sx < mid_x:  return 2
        return 3

    def weight_path(P, start_yx, goal_yx, tag=""):
        sy, sx = start_yx; gy, gx = goal_yx
        mid = f"_P{P}_s{sy}_{sx}__g{gy}_{gx}"
        if tag: mid = mid + f"_{tag}"
        return f"saves/weights_reservoir_to_out{mid}.npy"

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

    def run_episode(env_local, start_yx, goal_yx, animate=False, warmup=False,
                    eps_start=0.2, decay=0.995, eps_floor=0.05, writer=None,
                    maze_only=False, learning_mode="train"):
        nonlocal fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax
        if animate and fig is None:
            fig, weights_ax, res_spikes_ax, motor_spikes_ax, maze_ax = build_fig()

        try:
            state_t, coords_yx, _ = env_local.reset(start_coords=start_yx, goal_coords=goal_yx)
        except TypeError:
            state_t, coords_yx, _ = env_local.reset(start_coords=start_yx)

        if animate:
            _draw_scene(maze_ax, env_local, start_yx, goal_yx, coords_yx)
            if not maze_only:
                draw_reservoir_raster(res_spikes_ax, state_t, SIM_TIME, "Reservoir Spikes")
                draw_empty_raster(motor_spikes_ax, "Motor Spikes")
            if writer is not None:
                _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                fig.canvas.draw(); writer.grab_frame()

        print(f"[EP-START] mode={learning_mode} eps_start={eps_start:.4f} floor={eps_floor} decay={decay} warmup={warmup}")
        steps=0
        out_spikes=None
        eps = float(eps_start)

        for t in count():
            explore = (np.random.rand() < eps)

            try:
                action, out_spikes = model.select_action(state_t, SIM_TIME, explore)
                out_spikes = _ensure_tensor(out_spikes, torch.float32)
            except Exception:
                action = np.random.randint(NUM_ACTIONS)
                out_spikes = _fabricate_out_spikes(SIM_TIME, OUT_SIZE, NUM_ACTIONS, action)

            new_state_t, reward, terminated, new_coords_yx = env_local.step(action)
            steps += 1

            reward += STEP_PENALTY
            if terminated or (new_coords_yx == goal_yx):
                reward += GOAL_REWARD_BONUS

            if learning_mode == "warmup":
                delta_Q = model.Q_Learning(coords_yx, action, reward, new_coords_yx)
            elif learning_mode in ("train","eval_continue"):
                delta_Q = model.Q_Learning(coords_yx, action, reward, new_coords_yx)
                model.STDP_RL(int(np.sign(delta_Q)),
                              _ensure_tensor(state_t, torch.float32),
                              _ensure_tensor(out_spikes, torch.float32),
                              action)
                model.reset_state_variables()
                eps = max(eps_floor, eps * decay)
            elif learning_mode == "eval_frozen":
                pass

            if animate:
                _draw_scene(maze_ax, env_local, start_yx, goal_yx, new_coords_yx)
                if not maze_only:
                    draw_reservoir_raster(res_spikes_ax, state_t, SIM_TIME, "Reservoir Spikes")
                    draw_reservoir_raster(motor_spikes_ax, out_spikes, SIM_TIME, "Motor Spikes")
                if writer is not None:
                    _solidify_bg_for_gif(fig,(weights_ax,res_spikes_ax,motor_spikes_ax,maze_ax),maze_ax,writer)
                    fig.canvas.draw(); writer.grab_frame()

            reached_goal = (terminated or (new_coords_yx == goal_yx))
            if reached_goal or steps >= MAX_STEPS:
                if TERMINAL_CONS and reached_goal and learning_mode in ("train","eval_continue"):
                    try:
                        model.STDP_RL(+1,
                                      _ensure_tensor(state_t, torch.float32),
                                      _ensure_tensor(out_spikes, torch.float32),
                                      action)
                        model.reset_state_variables()
                        print("[TERMINAL] consolidation tick (+)")
                    except Exception as _e_term:
                        print(f"[TERMINAL] consolidation warn: {_e_term}")
                print(f"[EP-END] steps={steps} success={bool(reached_goal)} mode={learning_mode}")
                return steps, bool(reached_goal), float(eps)

            state_t, coords_yx = new_state_t, new_coords_yx

    def run_block(task_start_yx, task_goal_yx, P, episodes, animate_last, base_name, learning_mode,
                  eps_start, decay, eps_floor, maze_only):
        env_local = build_env(res_spike_trains); _apply_goal_to_env(env_local, task_goal_yx)
        eps_carry = float(eps_start)

        for ep in range(episodes):
            is_last = (ep == episodes-1) and animate_last
            if is_last:
                base = os.path.join(VIDEO_DIR if "TRAIN" in base_name else eval_video_dir, f"{base_name}_LAST")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation-{learning_mode.upper()}-LAST] Saving to: {out_path}")
                with writer.saving(plt.gcf(), out_path, dpi=120):
                    _draw_scene(maze_ax, env_local, task_start_yx, task_goal_yx, task_start_yx)
                    fig.canvas.draw(); writer.grab_frame()
                    _steps, _ok, eps_out = run_episode(
                        env_local, start_yx=task_start_yx, goal_yx=task_goal_yx,
                        animate=True, warmup=(learning_mode=="warmup"),
                        eps_start=eps_carry if learning_mode!="warmup" else eps_start,
                        decay=decay, eps_floor=eps_floor,
                        writer=writer, maze_only=maze_only, learning_mode=learning_mode
                    )
            else:
                _steps, _ok, eps_out = run_episode(
                    env_local, start_yx=task_start_yx, goal_yx=task_goal_yx,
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

            print(f"[Task P{P} s{task_start_yx[0]},{task_start_yx[1]}->g{task_goal_yx[0]},{task_goal_yx[1]}] Episode {ep+1}/{episodes} done.")

        return eps_carry

    print("\n================= TRAINING =================")
    for (start_yx, goal_yx) in TASKS:
        P = context_id_from_start(start_yx)
        print(f"\n=== Training for P={P} start {start_yx} -> goal {goal_yx} ===")

        model.q_table = defaultdict(zeros4)

        if WARMUP_EPS > 0:
            print(f"[WARMUP] {WARMUP_EPS} episodes (Q-only; ε constant in-episode; decays between episodes) P={P}")
            _ = run_block(start_yx, goal_yx, P, WARMUP_EPS, animate_last=False,
                          base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_WARMUP",
                          learning_mode="warmup", eps_start=1.0, decay=WARMUP_DECAY,
                          eps_floor=0.05, maze_only=False)

        eps_carry_train = run_block(start_yx, goal_yx, P, NUM_EPISODES, animate_last=ANIMATE_TRAINING,
                                    base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_TRAIN",
                                    learning_mode="train", eps_start=0.2, decay=TRAIN_DECAY,
                                    eps_floor=TRAIN_EPS_FLOOR, maze_only=False)
        print(f"[TRAIN] carried epsilon into eval: eps_carry_train={eps_carry_train:.4f} P={P}")

        wpath = weight_path(P, start_yx, goal_yx)
        save_synaptic_weights(wpath)
        _ = load_synaptic_weights_into_model(wpath)

        print("\n================= EVAL RUN (continue-learning) =================")
        _ = run_block(start_yx, goal_yx, P, episodes=1, animate_last=True,
                      base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_EVAL",
                      learning_mode="eval_continue", eps_start=float(eps_carry_train), decay=TRAIN_DECAY,
                      eps_floor=TRAIN_EPS_FLOOR, maze_only=True)

    if eval_tasks:
        print("\n================= EVAL-ONLY ON NEW TASKS (frozen) =================")
        eps0, dec, floor = 0.2, 1.0, TRAIN_EPS_FLOOR
        for (start_yx, goal_yx) in eval_tasks:
            P = context_id_from_start(start_yx)
            print(f"\n=== Eval-only (frozen) for P={P} NEW start {start_yx} -> goal {goal_yx} ===")
            wpath = weight_path(P, start_yx, goal_yx)
            loaded_ok = load_synaptic_weights_into_model(wpath)
            if not loaded_ok and load_weights_for_eval is not None:
                _ = load_synaptic_weights_into_model(load_weights_for_eval)

            model.q_table = defaultdict(zeros4)

            _ = run_block(start_yx, goal_yx, P, episodes=eval_episodes, animate_last=True,
                          base_name=f"task_P{P}_s{start_yx[0]}_{start_yx[1]}__g{goal_yx[0]}_{goal_yx[1]}_EVALONLY",
                          learning_mode="eval_frozen", eps_start=eps0, decay=dec, eps_floor=floor, maze_only=True)

            if save_weights_after_eval:
                wpath_after = weight_path(P, start_yx, goal_yx, tag="after_eval")
                save_synaptic_weights(wpath_after)

    print("[DONE]")

if __name__ == '__main__':
    primes = np.array([3,5,7,11,13,17,19,23,29,31,37,41,43,47,53])
    np.random.seed(2)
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
        'exc_size': 1200,
        'inh_size': 1,
        'out_size': 100*4,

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
        'env_path': None,
        'max_steps': 500,
        'episodes': 10,

        'tasks': [((0, 5), (11, 2)),
                  ((11, 2), (0, 5)),
                  ((9, 3), (2, 7))],

        'video_dir': "saves/anim",
        'num_actions': 4,

        'warmup_eps': 10,
        'warmup_decay': 0.995,
        'train_decay': 0.995,
        'train_eps_floor': 0.05,
        'terminal_consolidation': True,

        'exc_out_init_mode': 'random',
        'continue_learning_in_eval': True,

        'skip_training': False,
        'eval_tasks': [],
        'eval_episodes': 1,
        'load_weights_for_eval': None,
        'save_weights_after_eval': False,
        'eval_video_dir': "saves/anim_evalonly",
    }

    run(params)
