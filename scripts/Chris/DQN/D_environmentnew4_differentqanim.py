# D_environmentnew3_differentq.py
# STDP + Q-learning pipeline wired to the Dana-map environment
# (animation identical to pipeline_dana_env_stdp_q.py: weights, reservoir spikes,
#  motor spikes, GC raster, maze)
#
# Server-safe animation saving:
# - Uses MP4 via ffmpeg if available; else falls back to GIF (Pillow).
# - Files saved under params['video_dir'] (default: "saves/anim/").
# - One video per episode per start: e.g., saves/anim/start_2_0_ep_0001.mp4

from collections import defaultdict
from itertools import count
import os
import pickle as pkl

# --- headless backend for servers ---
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
from D_environmentnew3 import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

# ---------- Pickle-safe default factory for Q-table entries ----------
def zeros4():
    return np.zeros(4, dtype=float)

# -------------------- Helpers (same logic as your baseline) --------------------

def grid_cell_activity_generator(maze_size, gc_pop: GC_Population):
    x_range, y_range = maze_size
    activity = np.zeros((x_range, y_range, gc_pop.n_cells))
    for i in range(x_range):
        for j in range(y_range):
            activity[i, j] = gc_pop.activity((i, j))  # values in [0, 1]
    return activity


def spike_train_generator(gc_activity: np.array, sim_time, max_firing_rates):
    """
    Convert grid cell activity (in [0,1]) to spike trains.
    Output shape: (x, y, n_cells, sim_time)
    """
    time_denominator = 1000  # ms
    x_range, y_range, n_cells = gc_activity.shape
    spike_trains = np.zeros((*gc_activity.shape, sim_time))
    for i in range(x_range):
        for j in range(y_range):
            for k in range(n_cells):
                activity = gc_activity[i, j, k]
                max_freq = max_firing_rates[k]
                spike_rate = activity * max_freq / time_denominator  # spikes/ms
                if spike_rate > 0:
                    step_size = max(1, int(1 / spike_rate))  # ms between spikes
                    spike_trains[i, j, k, ::step_size] = 1
    return spike_trains


def simplify_spikes(spike_trains_1d: np.array, sum_len: int):
    """Sum every sum_len along time for compact plotting."""
    T = spike_trains_1d.shape[0]
    K = (T // sum_len) * sum_len
    return spike_trains_1d[:K].reshape(K // sum_len, sum_len).sum(axis=1)


def relevant_neurons(spike_train: torch.tensor, threshold: int = 4):
    total_spikes = spike_train.sum(axis=1)
    top_indices = np.where(total_spikes > threshold)[0]
    sorted_indices = top_indices[np.argsort(total_spikes[top_indices])][::-1]
    returned_indices, firing_rates = [], []
    for ind in sorted_indices:
        if total_spikes[ind] > threshold:
            returned_indices.append(ind)
            firing_rates.append(total_spikes[ind])
    return returned_indices, firing_rates


def generate_grid_out_weights(in_size, out_size, sparsity, w_range):
    _wmin, wmax = w_range
    w = np.zeros(in_size * out_size)
    num_ones = int(sparsity * in_size * out_size)
    if num_ones > 0:
        w[:num_ones] = 1
        np.random.shuffle(w)
        w *= wmax
    return w.reshape(in_size, out_size)


def generate_res_out_weights(in_size, out_size, sparsity, w_range):
    _wmin, wmax = w_range
    w = np.zeros(in_size * out_size)
    num_ones = int(sparsity * in_size * out_size)
    if num_ones > 0:
        w[:num_ones] = 1
        np.random.shuffle(w)
        w *= wmax
    return w.reshape(in_size, out_size)

# ---------------- GC spike visualization helpers (as in your pipeline) ----------------

def _to_numpy(arr):
    try:
        if torch.is_tensor(arr):
            return arr.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(arr)

def plot_gc_raster(gc_spike_trains, x, y, title=None, save=None, show=True):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]                           # (n_cells, sim_time)
    rows, cols = np.nonzero(spikes)            # 1's are spikes
    plt.figure(figsize=(8, 4))
    plt.scatter(cols, rows, s=1)
    plt.gca().invert_yaxis()
    plt.xlabel("Time (ms)")
    plt.ylabel("Grid cell index")
    plt.title(title or f"GC raster @ (x={x}, y={y})")
    plt.tight_layout()
    if save: plt.savefig(save, dpi=200)
    if show: plt.show()
    plt.close()

def plot_gc_heatmap_single_cell(gc_spike_trains, k, title=None, save=None, show=True):
    G = _to_numpy(gc_spike_trains)
    X, Y, n_cells, T = G.shape
    assert 0 <= k < n_cells, f"k out of range 0..{n_cells-1}"
    activity_xy = G[:, :, k, :].sum(axis=-1)   # (X, Y)
    plt.figure(figsize=(6, 4))
    plt.imshow(activity_xy.T, origin="upper", aspect="equal")
    plt.colorbar(label="Total spikes")
    plt.xlabel("x (columns 0..X-1)")
    plt.ylabel("y (rows 0..Y-1)")
    plt.title(title or f"GC cell {k}: total spikes over positions")
    plt.tight_layout()
    if save: plt.savefig(save, dpi=200)
    if show: plt.show()
    plt.close()

def plot_gc_barcodes(gc_spike_trains, x, y, bin_ms=5, title=None, save=None, show=True):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]                           # (n_cells, sim_time)
    T = spikes.shape[1]
    B = T // bin_ms
    simp = spikes[:, :B*bin_ms].reshape(spikes.shape[0], B, bin_ms).sum(axis=2)  # (n_cells, B)
    plt.figure(figsize=(8, 4))
    plt.imshow(simp, aspect='auto', interpolation=None, cmap='hot')
    plt.xlabel(f"Time bins (size={bin_ms} ms)")
    plt.ylabel("Grid cell index")
    plt.title(title or f"GC barcodes @ (x={x}, y={y})")
    plt.tight_layout()
    if save: plt.savefig(save, dpi=200)
    if show: plt.show()
    plt.close()

def draw_gc_raster_on_axes(ax, gc_spike_trains, x, y, title=None):
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]                           # (n_cells, sim_time)
    rows, cols = np.nonzero(spikes)
    ax.scatter(cols, rows, s=1)
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GC idx")
    ax.set_title(title or f"GC spikes @ (x={x}, y={y})")

# --------- fabricate minimal out spikes when motor layer is silent ---------
def _fabricate_out_spikes(T: int, out_size: int, num_actions: int, action: int) -> torch.Tensor:
    """
    Create a one-timestep blip in the chosen action's group so STDP has a target.
    """
    group = out_size // num_actions
    a0, a1 = action * group, (action + 1) * group
    fake = torch.zeros(T, out_size)
    fake[-1, a0:a1] = 1
    return fake

# --------- animation writer helper (MP4 if ffmpeg, else GIF) ---------
def _make_writer(out_base: str, fps: int = 20, bitrate: int = 1800):
    # Try to detect ffmpeg availability in matplotlib
    def _has_ffmpeg():
        try:
            return getattr(_anim.writers, "is_available", getattr(_anim.writers, "isAvailable", lambda x: False))("ffmpeg")
        except Exception:
            return False
    if _has_ffmpeg():
        return FFMpegWriter(fps=fps, bitrate=bitrate), f"{out_base}.mp4"
    else:
        return PillowWriter(fps=max(5, int(fps * 0.75))), f"{out_base}.gif"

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

    os.makedirs("saves", exist_ok=True)
    os.makedirs(VIDEO_DIR, exist_ok=True)

    # 1) Env size
    base_env = DanaMaze(width=12, height=8, trace_length=TRACE_LENGTH)
    MAZE_SIZE = (base_env.width, base_env.height)  # (X, Y)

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
                # ================= PASS (n_inputs, time) AS EXPECTED BY Reservoir.get_spikes =================
                gc_xy = gc_spike_trains[x, y]  # shape (n_cells, SIM_T)
                if gc_xy.ndim != 2 or gc_xy.shape[0] != n_cells or gc_xy.shape[1] != SIM_T:
                    raise ValueError(f"GC spikes at ({x},{y}) have shape {gc_xy.shape}, expected ({n_cells}, {SIM_T})")

                # Ensure numpy float32 for torch.Tensor(...) inside get_spikes
                if isinstance(gc_xy, torch.Tensor):
                    input_mat = gc_xy.detach().cpu().numpy().astype(np.float32)
                else:
                    input_mat = np.asarray(gc_xy, dtype=np.float32)

                # Reservoir expects (n, T); it will do .T and unsqueeze(1) → (T, 1, n)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)

                # -------- Normalize shapes to (T, size) and cast to float --------
                # Expect (T, 1, size): squeeze batch dim=1 if present
                if exc_spikes.dim() == 3 and exc_spikes.size(1) == 1:
                    exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim() == 3 and inh_spikes.size(1) == 1:
                    inh_spikes = inh_spikes.squeeze(1)
                # If shape is (1, T, size), transpose to (T, size)
                if exc_spikes.dim() == 3 and exc_spikes.size(0) == 1 and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.squeeze(0)
                    inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0) != SIM_T and exc_spikes.size(1) == SIM_T:
                    exc_spikes = exc_spikes.transpose(0, 1)
                    inh_spikes = inh_spikes.transpose(0, 1)
                # Cast bool -> float32
                exc_spikes = exc_spikes.to(torch.float32)
                inh_spikes = inh_spikes.to(torch.float32)
                # -----------------------------------------------------------------

                # Store (T, exc+inh)
                res_spike_trains[x, y] = torch.cat((exc_spikes, inh_spikes), dim=-1)
                # ================= END PASS (n_inputs, time) =================================================

        if PLOT:
            fig = plt.figure(figsize=(11, 11))
            gs = fig.add_gridspec(MAZE_SIZE[0]*2+1, MAZE_SIZE[1]*2+1)
            fp_ax = fig.add_subplot(gs[:MAZE_SIZE[0], :MAZE_SIZE[1]])
            gc_pop.plot_peaks([-1, MAZE_SIZE[0]], [-1, MAZE_SIZE[1]], fig=fig, ax=fp_ax)
            fp_ax.grid(True)

            for x in range(MAZE_SIZE[0]):
                for y in range(MAZE_SIZE[1]):
                    ax = fig.add_subplot(gs[MAZE_SIZE[0]+x+1, y])
                    ax.imshow(simplify_spikes(gc_spike_trains[x, y], 5), aspect='auto', cmap='hot', interpolation=None)
                    ax.set_xticks([]); ax.set_yticks([])
            for x in range(MAZE_SIZE[0]):
                for y in range(MAZE_SIZE[1]):
                    ax = fig.add_subplot(gs[MAZE_SIZE[0]+x+1, y+MAZE_SIZE[1]+1])
                    ax.imshow(simplify_spikes(res_spike_trains[x, y].T, 5), aspect='auto', cmap='hot', interpolation=None)
                    ax.set_xticks([]); ax.set_yticks([])

            plt.savefig("spike_trains_grid.png", dpi=200)
            # plt.show()  # headless; saved instead

            # Optional static GC visuals
            sx = min(3, MAZE_SIZE[0]-1)
            sy = min(5, MAZE_SIZE[1]-1)
            plot_gc_raster(gc_spike_trains, sx, sy, save=f"gc_raster_{sx}_{sy}.png", show=False)
            plot_gc_barcodes(gc_spike_trains, sx, sy, bin_ms=5, save=f"gc_barcodes_{sx}_{sy}.png", show=False)
            plot_gc_heatmap_single_cell(gc_spike_trains, k=0, save="gc_cell0_heatmap.png", show=False)

        if SAVE_FILE:
            os.makedirs("saves", exist_ok=True)
            with open(f"saves/{SAVE_FILE}", "wb") as f:
                pkl.dump(res_spike_trains, f)
            with open("saves/grid_spikes.pkl", "wb") as f:
                pkl.dump(gc_spike_trains, f)

    else:
        with open(f"saves/{LOAD_FROM_FILE}", "rb") as f:
            res_spike_trains = pkl.load(f)
        with open("saves/grid_spikes.pkl", "rb") as f:
            gc_spike_trains = pkl.load(f)
        if PLOT:
            sx = min(3, MAZE_SIZE[0]-1)
            sy = min(5, MAZE_SIZE[1]-1)
            plot_gc_raster(gc_spike_trains, sx, sy, save=f"gc_raster_{sx}_{sy}.png", show=False)
            plot_gc_barcodes(gc_spike_trains, sx, sy, bin_ms=5, save=f"gc_barcodes_{sx}_{sy}.png", show=False)
            plot_gc_heatmap_single_cell(gc_spike_trains, k=0, save="gc_cell0_heatmap.png", show=False)

    # 3) STDP + Q-learning model
    w_exc_out = generate_res_out_weights(EXC_SIZE + INH_SIZE, OUT_SIZE, SPARSITIES['exc_out'], RANGES['exc_out'])
    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE))
    model = STDP_Q_Learning(
        in_size=EXC_SIZE + INH_SIZE,
        out_size=OUT_SIZE,
        w_exc_out=w_exc_out,
        w_out_out=w_out_out,
        exploration=1,
        alpha=ALPHA,
        gamma=GAMMA,
        num_actions=4,
        wmin=RANGES['exc_out'][0],
        wmax=RANGES['exc_out'][1],
        decay=DECAY,
        lr=LR,
        hyper_params=HYPERPARAMS,
    )

    # 4) Dana-map env with reservoir spikes
    env = Grid_Cell_Maze_Environment(
        width=MAZE_SIZE[0],
        height=MAZE_SIZE[1],
        in_spikes=res_spike_trains,
        trace_length=TRACE_LENGTH,
        load_from=ENV_PATH,
    )
    try:
        env.maze.end_cell = env.maze[0,2] #set goal
    except Exception:
        #In case your class uses a different attribute
        if hasattr(env, "end_cell"):
            env.end_cell = env.maze[0,2]
        else:
            raise
    #Recompute reward trace since it depends on the goal
    if hasattr(env, "calculate_reward_trace"):
        env.reward_trace=env.calculate_reward_trace()

    # --- Animation panes (identical layout + GC raster panel) ---
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12, 6))
        gs = gridspec.GridSpec(3, 4)
        weights_ax      = fig.add_subplot(gs[0, 0])
        res_spikes_ax   = fig.add_subplot(gs[1, 0])
        motor_spikes_ax = fig.add_subplot(gs[2, 0])
        gc_spikes_ax    = fig.add_subplot(gs[1, 1])      # GC raster panel
        maze_ax         = fig.add_subplot(gs[0:3, 2:4])  # Maze on the right
    else:
        fig = None
        weights_ax = res_spikes_ax = motor_spikes_ax = gc_spikes_ax = maze_ax = None

    # -------------------- Episode runner (same behavior) -------------------
    def run_episode(start_coords, animate=False, warmup=False, eps=1.0, decay=0.999, writer=None):
        state, coords, _ = env.reset(start_coords=start_coords)
        history = []
        out_spikes = None
        for t in count():
            if animate and fig is not None:
                weights_ax.clear(); res_spikes_ax.clear(); motor_spikes_ax.clear(); gc_spikes_ax.clear(); maze_ax.clear()
                model.plot_weights(ax=weights_ax)
                model.plot_spikes(ax=res_spikes_ax, spikes=state, title="Reservoir Spikes")
                draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, coords[0], coords[1], title=f"GC @ {coords}")
                if out_spikes is not None:
                    model.plot_spikes(ax=motor_spikes_ax, spikes=out_spikes, title="Motor Spikes")
                else:
                    motor_spikes_ax.set_title("Motor Spikes")
                env.plot(coords, q_table=model.q_table, ax=maze_ax, state_behavior=None)
                plt.tight_layout()
                # --- save a frame ---
                if writer is not None:
                    writer.grab_frame()
                else:
                    # fallback (interactive) – not used on headless servers
                    plt.pause(0.00001)

            explore = eps > np.random.rand()  # epsilon-greedy
            if not warmup:
                # Tolerate silent output layer without editing STDP_Q_Learning.py
                try:
                    action, out_spikes = model.select_action(state, SIM_TIME, explore)
                except Exception:
                    if explore:
                        action = np.random.randint(model.num_actions)
                    else:
                        action = np.argmax(model.q_table[coords]) if coords in model.q_table else np.random.randint(model.num_actions)
                    out_spikes = _fabricate_out_spikes(SIM_TIME, model.out_size, model.num_actions, action)
            else:
                if explore:
                    action = np.random.randint(model.num_actions)
                else:
                    action = np.argmax(model.q_table[coords]) if coords in model.q_table else np.random.randint(model.num_actions)

            new_state, reward, terminated, new_coords = env.step(action)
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

    # -------------------- Two separate Q-tables ------------------------
    STARTS = [(11, 5), (9, 7)]
    q_tables = {s: defaultdict(zeros4) for s in STARTS}

    def train_for_start(start, warmup_eps=500, train_eps=NUM_EPISODES):
        print(f"\n=== Training Q-table for start {start} ===")
        model.q_table = q_tables[start]

        # Warmup (no animation)
        for _ in range(warmup_eps):
            _history, _ = run_episode(start_coords=start, animate=False, warmup=True, eps=1.0, decay=0.999)

        # Training (per-episode video if requested)
        ep_lengths = []
        x, y = start
        for ep in range(train_eps):
            if ANIMATE_TRAINING:
                base = os.path.join(VIDEO_DIR, f"start_{x}_{y}_ep_{ep+1:04d}")
                writer, out_path = _make_writer(base, fps=20, bitrate=1800)
                print(f"[Animation] Saving to: {out_path}")
                with writer.saving(fig, out_path, dpi=120):
                    history, _ = run_episode(start_coords=start, animate=True, warmup=False, eps=0.1, decay=0.999, writer=writer)
            else:
                history, _ = run_episode(start_coords=start, animate=False, warmup=False, eps=0.1, decay=0.999, writer=None)

            ep_lengths.append(len(history))
            print(f"[Start {start}] Episode {ep+1}/{train_eps} - Steps: {len(history)}")

        # Save per-start Q-table
        os.makedirs("saves", exist_ok=True)
        with open(f"saves/qtable_start_{x}_{y}.pkl", "wb") as f:
            pkl.dump(dict(q_tables[start]), f)

        # Optional curve
        plt.figure()
        plt.plot(ep_lengths, label=f'{start} episode length')
        plt.legend()
        plt.title(f"Training Curve (steps) for start {start}")
        plt.savefig(f"saves/training_curve_{x}_{y}.png", dpi=200)
        plt.close()

    # Train both starts
    for s in STARTS:
        q_tables[s] = defaultdict(zeros4)
        train_for_start(s, warmup_eps=500, train_eps=NUM_EPISODES)

# ------------------------------- Entry point -----------------------------------

if __name__ == '__main__':
    primes = np.array([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53])
    np.random.seed(2)
    params = {
        'plot': False,                     # set True to dump static GC plots too
        'animate_training': True,          # animation includes GC raster panel
        'save_file': "5000_res_dana.pkl",  # reservoir spikes cache
        'load_from_file': "5000_res_dana.pkl",          # set None to regenerate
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
        'alpha': 0.01,   # Q-learning rate
        'gamma': 0.99,   # discount factor
        'decay': 0.5,    # synaptic decay (if used)
        'lr': 0.01,      # STDP-RL learning rate
        'trace_length': 0,
        'env_path': None,
        'max_steps': 1000,
        'episodes': 10,
        'video_dir': "saves/anim",  # <-- videos will be saved here
    }

    # Convenience globals expected inside run()
    ALPHA = params['alpha']; GAMMA = params['gamma']; DECAY = params['decay']; LR = params['lr']
    TRACE_LENGTH = params['trace_length']; ENV_PATH = params['env_path']; MAX_STEPS = params['max_steps']

    run(params)
