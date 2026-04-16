# D_environmentnew6_differentqanim.py
# Panels:
#   - Weights, Reservoir, Motor -> GC-style (transparent bg, blue square markers)
#   - Maze -> UNTOUCHED (old style exactly as env.plot renders it)
# Other behavior unchanged.

from collections import defaultdict
from itertools import count
import os
import pickle as pkl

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

# ---------------- Visualization helpers (transparent + blue) ----------------

BLUE = "#1976d2"  # GC panel blue

def _to_numpy(arr):
    try:
        if torch.is_tensor(arr):
            return arr.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(arr)

def _to_time_neuron(spikes_2d, sim_time):
    S = _to_numpy(spikes_2d)
    if S.ndim != 2:
        S = S.reshape(S.shape[0], -1)
    T, N = S.shape
    if T != sim_time and N == sim_time:
        S = S.T
    return S  # (T, N)

def apply_transparent(ax):
    ax.set_facecolor((1, 1, 1, 0))  # transparent
    for spine in ax.spines.values():
        spine.set_alpha(0.3)

def draw_gc_raster_on_axes(ax, gc_spike_trains, x, y, title=None):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]  # (n_cells, sim_time)
    r, c = np.nonzero(spikes > 0)
    ax.clear()
    apply_transparent(ax)
    ax.scatter(c, r, s=1, c=BLUE, marker="s")
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GC idx")
    ax.set_title(title or f"GC @ (x={x}, y={y})")

def draw_spike_raster_on_axes(ax, spikes_2d, sim_time, title):
    S = _to_time_neuron(spikes_2d, sim_time)  # (T, N)
    tx, ny = np.nonzero(S.T > 0)              # time on X, neuron on Y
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

# --------- fabricate tiny motor spikes when missing ---------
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

# -------------------- LIVE weights (never stale) --------------------

def _densify(x):
    try:
        if hasattr(x, "layout") and str(x.layout).endswith("sparse"):
            x = x.to_dense()
    except Exception:
        pass
    return x

def _locate_live_exc_out_matrix(model, in_size, out_size):
    """
    Return: (getter, transpose_flag) or (None, False) if not found.
    """
    target_shapes = [(in_size, out_size), (out_size, in_size)]

    # A) explicit getter methods
    for gname in ("get_exc_out_weights", "get_out_weights", "get_weights"):
        g = getattr(model, gname, None)
        if callable(g):
            def _getter(call=g):
                M = call()
                M = _densify(M)
                M = M.detach().cpu().numpy() if hasattr(M, "detach") else np.asarray(M)
                return M
            try:
                M = _getter()
                if tuple(M.shape) == (in_size, out_size):
                    return _getter, False
                if tuple(M.shape) == (out_size, in_size):
                    return _getter, True
            except Exception:
                pass

    # B) connection containers
    for name in ("connections", "conns"):
        conns = getattr(model, name, None)
        if conns is None:
            continue
        try:
            items = conns.items() if hasattr(conns, "items") else enumerate(conns)
            for key, conn in items:
                Wm = getattr(conn, "w", None)
                if Wm is None:
                    continue
                Wm = _densify(Wm)
                shp = tuple(getattr(Wm, "shape", ()))
                if shp in target_shapes:
                    def _getter(Wref=Wm):
                        M = _densify(Wref)
                        return M.detach().cpu().numpy() if hasattr(M, "detach") else np.asarray(M)
                    return _getter, (shp == (out_size, in_size))
        except Exception:
            pass

    # C) direct attributes
    try:
        for attr, val in vars(model).items():
            candidate = getattr(val, "w", val)
            candidate = _densify(candidate)
            shp = tuple(getattr(candidate, "shape", ()))
            if shp in target_shapes:
                def _getter(Mref=candidate):
                    M = _densify(Mref)
                    return M.detach().cpu().numpy() if hasattr(M, "detach") else np.asarray(M)
                return _getter, (shp == (out_size, in_size))
    except Exception:
        pass

    return None, False

def draw_weights_panel(ax, get_live_W, transpose_flag):
    ax.clear()
    apply_transparent(ax)
    ax.set_title("Synaptic Weights (exc→out)")
    if get_live_W is None:
        ax.text(0.5, 0.5, "Unavailable (live weights not found)",
                ha="center", va="center", color=BLUE)
        return
    try:
        W = get_live_W()
        if transpose_flag:
            W = W.T
        r, c = np.nonzero(W > 1e-9)
        if r.size > 300_000:
            idx = np.random.choice(r.size, 300_000, replace=False)
            r, c = r[idx], c[idx]
        # match GC style: small blue squares
        ax.scatter(c, r, s=1.0, c=BLUE, marker="s")
        ax.invert_yaxis()
        ax.set_xlabel("Out idx"); ax.set_ylabel("In idx")
    except Exception as e:
        ax.text(0.5, 0.5, f"Unavailable ({e})", ha="center", va="center", color=BLUE)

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
        w_inh_inh = -generate_grid_out_weights(INH_SIZE, INH_SIZE, SPARSITIES['inh_inh'], RANGES['inh_inh'])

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
                    raise ValueError(f"GC spikes at ({x},{y}) have shape {gc_xy.shape}, expected ({gc_pop.n_cells}, {SIM_T})")
                input_mat = gc_xy.detach().cpu().numpy().astype(np.float32) if isinstance(gc_xy, torch.Tensor) \
                            else np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                if exc_spikes.dim() == 3 and exc_spikes.size(1) == 1:
                    exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim() == 3 and inh_spikes.size(1) == 1:
                    inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim() == 3 and exc_spikes.size(0) == 1 and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.squeeze(0); inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0) != SIM_T and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.transpose(0, 1); inh_spikes = inh_spikes.transpose(0, 1)

                exc_spikes = exc_spikes.to(torch.float32); inh_spikes = inh_spikes.to(torch.float32)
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

    # 3) STDP + Q-learning model (shared; swap q_table per task)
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
    if not hasattr(model, "out_size"):    model.out_size    = OUT_SIZE

    # Bind LIVE weights getter (only)
    WEIGHT_GETTER, TRANSPOSE_FLAG = _locate_live_exc_out_matrix(model, EXC_SIZE + INH_SIZE, OUT_SIZE)
    if WEIGHT_GETTER is None:
        print("[WARN] Synaptic Weights panel: live exc→out weights not found. "
              "Panel will show 'Unavailable' to avoid stale visuals.")

    # -------- Animation figure (transparent) --------
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12, 6))
        fig.patch.set_alpha(0.0)  # transparent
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

        for t in count():
            if animate and t >= 0:
                # Clear & unify style (only the 3 panels; leave maze alone)
                weights_ax.clear(); res_spikes_ax.clear(); motor_spikes_ax.clear(); gc_spikes_ax.clear(); maze_ax.clear()
                for ax_ in (weights_ax, res_spikes_ax, motor_spikes_ax, gc_spikes_ax, maze_ax):
                    apply_transparent(ax_)

                # 1) Synaptic Weights — GC-style blue squares
                draw_weights_panel(weights_ax, WEIGHT_GETTER, TRANSPOSE_FLAG)

                # 2) Reservoir raster — GC-style
                draw_spike_raster_on_axes(res_spikes_ax, state, SIM_TIME, "Reservoir Spikes")

                # 3) GC raster — GC-style (reference)
                draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, coords[0], coords[1], title=f"GC @ {coords}")

                # 4) Motor raster — GC-style
                if out_spikes is not None:
                    draw_spike_raster_on_axes(motor_spikes_ax, out_spikes, SIM_TIME, "Motor Spikes")
                else:
                    draw_empty_raster(motor_spikes_ax, "Motor Spikes")

                # 5) Maze — DO NOT TOUCH (old style from env)
                env_local.plot(coords, q_table=None, ax=maze_ax, state_behavior=None)

                plt.tight_layout()
                if writer is not None:
                    writer.grab_frame()
                else:
                    plt.pause(0.00001)

            # action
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

            # step
            new_state, reward, terminated, new_coords = env_local.step(action)
            delta_Q = model.Q_Learning(coords, action, reward, new_coords)

            if not warmup:
                model.STDP_RL(np.sign(delta_Q), state, out_spikes, action)
                model.reset_state_variables()

            eps *= decay
            history.append((coords, action, reward, new_coords, delta_Q))
            print(f"[t={t+1:04d}] R={reward:.2f} ΔQ={np.sign(delta_Q):+} explore={explore} eps={eps:.3f}")

            if terminated or t >= MAX_STEPS:
                print(f"Episode finished after {t+1} timesteps")
                break

            state, coords = new_state, new_coords

        return history, eps

    # -------------------- Train per (start, goal) with its own Q-table --------------------
    q_tables = {}

    def train_for_task(start, goal, warmup_eps=500, train_eps=NUM_EPISODES):
        env_local = build_env()

        print(f"\n=== Training Q-table for start {start} → goal {goal} ===")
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
            print(f"[Task s{sx},{sy}→g{gx},{gy}] Episode {ep+1}/{train_eps} - Steps: {len(history)}")

        # Save per-task Q-table
        with open(f"saves/qtable_start_{sx}_{sy}__goal_{gx}_{gy}.pkl", "wb") as f:
            pkl.dump(dict(q_tables[(start, goal)]), f)

        # Optional curve
        plt.figure()
        plt.plot(ep_lengths, label=f'start {start} → goal {goal}', color=BLUE)
        plt.legend()
        plt.title(f"Training Curve (steps) for start {start} → goal {goal}")
        plt.savefig(f"saves/training_curve_s{sx}_{sy}__g{gx}_{gy}.png", dpi=200, transparent=True)
        plt.close()

    for (start_xy, goal_xy) in TASKS:
        train_for_task(start_xy, goal_xy, warmup_eps=500, train_eps=NUM_EPISODES)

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
        'tasks': [((2, 0), (0, 2)),
                  ((5, 2), (0, 2))],
        'num_actions': 4,
    }

    ALPHA = params['alpha']; GAMMA = params['gamma']; DECAY = params['decay']; LR = params['lr']
    TRACE_LENGTH = params['trace_length']; ENV_PATH = params['env_path']; MAX_STEPS = params['max_steps']

    run(params)
