# pipeline_dana_env_stdp_q.py
# STDP + Q-learning pipeline wired to the Dana-map environment in
#   D_environmentnew3 (your environment)
#
# Q-table rule preserved:
#   keys = (column, row) == (y, x)
#   values = [N, E, S, W]
#
# Requirements:
#   - Grid_Cells.py (GC_Population)
#   - Reservoir.py (Reservoir)
#   - STDP_Q_Learning.py (STDP_Q_Learning)
#   - D_environmentnew3.py (Maze_Environment, Grid_Cell_Maze_Environment)

from collections import defaultdict
from itertools import count
import os
import pickle as pkl

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning

# Import your exact environment module
from D_environmentnew3 import (
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment
)

# -------------------- Helpers (same logic as your baseline) --------------------

def grid_cell_activity_generator(maze_size, gc_pop: GC_Population):
    # maze_size = (X, Y) where X is horizontal range (rows), Y is vertical range (cols)
    x_range, y_range = maze_size
    activity = np.zeros((x_range, y_range, gc_pop.n_cells))
    for i in range(x_range):
        for j in range(y_range):
            pos = (i, j)  # (x, y)
            a = gc_pop.activity(pos)  # values in [0, 1]
            activity[i, j] = a
    return activity


def spike_train_generator(gc_activity: np.array, sim_time, max_firing_rates):
    """
    Convert grid cell activity (in [0,1]) to spike trains.
    Output shape: (x, y, n_cells, sim_time)
    """
    time_denominator = 1000  # working in ms
    x_range, y_range, n_cells = gc_activity.shape
    spike_trains = np.zeros((*gc_activity.shape, sim_time))
    for i in range(x_range):
        for j in range(y_range):
            for k in range(n_cells):
                activity = gc_activity[i, j, k]
                max_freq = max_firing_rates[k]
                spike_rate = activity * max_freq / time_denominator  # spikes/ms
                spike_train = np.zeros(sim_time)
                if spike_rate != 0:
                    step_size = max(1, int(1 / spike_rate))  # ms between spikes
                    spike_train[::step_size] = 1
                spike_trains[i, j, k] = spike_train
    return spike_trains


def simplify_spikes(spike_trains: np.array, sum_len: int):
    """Sum every sum_len along time for compact plotting."""
    return spike_trains.reshape(spike_trains.shape[0], sum_len, -1).sum(axis=1)


def relevant_neurons(spike_train: torch.tensor, threshold: int = 4):
    """Return indices of presyn neurons with >threshold total spikes."""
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
    wmin, wmax = w_range
    w = np.zeros(in_size * out_size)
    num_ones = int(sparsity * in_size * out_size)
    w[:num_ones] = 1
    np.random.shuffle(w)
    w *= wmax   # start unified strength on present synapses
    return w.reshape(in_size, out_size)


def generate_res_out_weights(in_size, out_size, sparsity, w_range):
    wmin, wmax = w_range
    w = np.zeros(in_size * out_size)
    num_ones = int(sparsity * in_size * out_size)
    w[:num_ones] = 1
    np.random.shuffle(w)
    w *= wmax
    return w.reshape(in_size, out_size)


# ---------------- GC spike visualization helpers (inserted) --------------------

def _to_numpy(arr):
    """Accept numpy or torch tensors and return a numpy array."""
    try:
        import torch
        if torch.is_tensor(arr):
            return arr.detach().cpu().numpy()
    except Exception:
        pass
    return np.asarray(arr)

def plot_gc_raster(gc_spike_trains, x, y, title=None, save=None, show=True):
    """
    Raster for all grid cells at a single (x,y) position.
    gc_spike_trains: (X, Y, n_cells, sim_time)  with 0/1 spikes
    (x,y): position indices (Dana-style: x=columns/right, y=rows/down)
    """
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]                           # (n_cells, sim_time)
    rows, cols = np.nonzero(spikes)            # 1's are spikes

    plt.figure(figsize=(8, 4))
    plt.scatter(cols, rows, s=1)
    plt.gca().invert_yaxis()                   # nicer raster look
    plt.xlabel("Time (ms)")
    plt.ylabel("Grid cell index")
    plt.title(title or f"GC raster @ (x={x}, y={y})")
    plt.tight_layout()
    if save: plt.savefig(save, dpi=200)
    if show: plt.show()
    plt.close()

def plot_gc_heatmap_single_cell(gc_spike_trains, k, title=None, save=None, show=True):
    """
    Heatmap of total spikes for GC cell k across the whole map.
    Keeps Dana-style axes (y downward).
    """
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
    """
    Time-binned 'barcode' (heatmap) of spikes for all GCs at (x,y).
    """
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
    """
    Same raster as plot_gc_raster(), but draws into an existing Matplotlib Axes.
    Useful inside your training animation loop.
    """
    G = _to_numpy(gc_spike_trains)
    spikes = G[x, y]                           # (n_cells, sim_time)
    rows, cols = np.nonzero(spikes)
    ax.scatter(cols, rows, s=1)
    ax.invert_yaxis()
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GC idx")
    ax.set_title(title or f"GC spikes @ (x={x}, y={y})")


# ------------------------------ Main pipeline ---------------------------------

def run(parameters: dict):
    ## Parameters (same knobs as your baseline)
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
    ENV_PATH          = parameters['env_path']   # optional saved env path
    MAX_STEPS         = parameters['max_steps']
    NUM_EPISODES      = parameters['episodes']

    # 1) Build a base env to read true size from your Dana-map setup
    base_env = DanaMaze(width=12, height=8, trace_length=TRACE_LENGTH)
    # IMPORTANT: MAZE_SIZE must be (X, Y) = (env.width, env.height) so samples[x, y] == cell.coordinates
    MAZE_SIZE = (base_env.width, base_env.height)  # e.g., (12, 8)

    # 2) If we’re not loading precomputed reservoir spikes, generate them
    if not LOAD_FROM_FILE:
        ## Grid cell population and activity ##
        gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MOD, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)

        gc_activity = grid_cell_activity_generator(MAZE_SIZE, gc_pop)
        gc_spike_trains = spike_train_generator(gc_activity, sim_time=SIM_TIME, max_firing_rates=gc_pop.max_firing_rates)

        ## Reservoir ##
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

        # res_spike_trains shape: (X, Y, time, exc+inh) — index as res_spike_trains[x, y]
        SIM_T = SIM_TIME
        res_spike_trains = torch.zeros(MAZE_SIZE[0], MAZE_SIZE[1], SIM_T, EXC_SIZE + INH_SIZE)
        for x in range(MAZE_SIZE[0]):
            for y in range(MAZE_SIZE[1]):
                exc_spikes, inh_spikes = reservoir.get_spikes(gc_spike_trains[x, y], sim_time=SIM_T)
                # (time, exc) and (time, inh) -> concat on feature dim
                res_spike_trains[x, y] = torch.concat((exc_spikes, inh_spikes), dim=2).squeeze(1)  # (time, exc+inh)

        # ------- (Optional) Visualization -------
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
            plt.show()

            # NEW: quick GC spike visuals
            sx = min(3, MAZE_SIZE[0]-1)
            sy = min(5, MAZE_SIZE[1]-1)
            plot_gc_raster(gc_spike_trains, sx, sy, save=f"gc_raster_{sx}_{sy}.png", show=False)
            plot_gc_barcodes(gc_spike_trains, sx, sy, bin_ms=5, save=f"gc_barcodes_{sx}_{sy}.png", show=False)
            plot_gc_heatmap_single_cell(gc_spike_trains, k=0, save="gc_cell0_heatmap.png", show=False)

        if SAVE_FILE:
            os.makedirs("saves", exist_ok=True)
            with open(f"saves/{SAVE_FILE}", "wb") as f:
                pkl.dump(res_spike_trains, f)
            with open(f"saves/grid_spikes.pkl", "wb") as f:
                pkl.dump(gc_spike_trains, f)

    else:
        with open(f"saves/{LOAD_FROM_FILE}", "rb") as f:
            res_spike_trains = pkl.load(f)
        with open(f"saves/grid_spikes.pkl", "rb") as f:
            gc_spike_trains = pkl.load(f)

        # Optional static GC plots when loading
        if PLOT:
            sx = min(3, MAZE_SIZE[0]-1)
            sy = min(5, MAZE_SIZE[1]-1)
            plot_gc_raster(gc_spike_trains, sx, sy, save=f"gc_raster_{sx}_{sy}.png", show=False)
            plot_gc_barcodes(gc_spike_trains, sx, sy, bin_ms=5, save=f"gc_barcodes_{sx}_{sy}.png", show=False)
            plot_gc_heatmap_single_cell(gc_spike_trains, k=0, save="gc_cell0_heatmap.png", show=False)

    # 3) STDP + Q-learning model (same mechanics)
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

    # 4) Create the Dana-map grid-cell environment with samples
    env = Grid_Cell_Maze_Environment(
        width=MAZE_SIZE[0],
        height=MAZE_SIZE[1],
        in_spikes=res_spike_trains,
        trace_length=TRACE_LENGTH,
        load_from=ENV_PATH  # if you saved an env pickle earlier; else None
    )

    # --- Animation panes (now includes GC spikes panel) ---
    if ANIMATE_TRAINING:
        fig = plt.figure(figsize=(12, 6))
        # Expand to 3x4 so we can show a GC raster panel
        gs = gridspec.GridSpec(3, 4)
        weights_ax     = fig.add_subplot(gs[0, 0])
        res_spikes_ax  = fig.add_subplot(gs[1, 0])
        motor_spikes_ax= fig.add_subplot(gs[2, 0])
        gc_spikes_ax   = fig.add_subplot(gs[1, 1])      # NEW panel
        maze_ax        = fig.add_subplot(gs[0:3, 2:4])  # Maze uses last two columns

    def run_episode(animate=False, warmup=False, eps=1.0, decay=0.99):
        # Start (coords are (x, y) == (column, row))
        start_coords = (2, 0)  # adjust as desired and valid
        state, coords, _ = env.reset(start_coords=start_coords)

        history = []
        for t in count():
            if animate and t > 0:
                state_behavior = None  # hook for evaluation grid if needed

                weights_ax.clear(); res_spikes_ax.clear(); motor_spikes_ax.clear(); maze_ax.clear(); gc_spikes_ax.clear()
                model.plot_weights(ax=weights_ax)
                model.plot_spikes(ax=res_spikes_ax, spikes=state, title="Reservoir Spikes")
                # Show GC spikes at current position
                draw_gc_raster_on_axes(gc_spikes_ax, gc_spike_trains, coords[0], coords[1], title=f"GC @ {coords}")
                # Motor spikes from the last action selection (if available)
                if 'out_spikes' in locals():
                    model.plot_spikes(ax=motor_spikes_ax, spikes=out_spikes, title="Motor Spikes")
                else:
                    motor_spikes_ax.set_title("Motor Spikes")
                env.plot(coords, q_table=model.q_table, ax=maze_ax, state_behavior=state_behavior)
                plt.tight_layout(); plt.pause(0.00001)

            explore = eps > np.random.rand()  # epsilon-greedy
            if not warmup:
                action, out_spikes = model.select_action(state, SIM_TIME, explore)
            else:
                if explore:
                    action = np.random.randint(model.num_actions)
                else:
                    action = np.argmax(model.q_table[coords]) if coords in model.q_table else np.random.randint(model.num_actions)

            new_state, reward, terminated, new_coords = env.step(action)
            # Q-table rule preserved: keys are (column, row); values are [N, E, S, W]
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

    # 5) Warmup then training
    print("Warming up Q-Table...")
    ep_lengths = []
    universal_history = []

    for episode in range(500):
        history, eps = run_episode(animate=False, warmup=True, eps=1.0, decay=0.999)
        ep_lengths.append(len(history))
        universal_history.append(history)

    print("Training model...")
    epsilon = 0.1
    for episode in range(NUM_EPISODES):
        history, epsilon = run_episode(animate=ANIMATE_TRAINING, warmup=False, eps=epsilon)
        ep_lengths.append(len(history))
        print(f"Episode {episode+1}/{NUM_EPISODES} - Steps: {len(history)}")
        universal_history.append(history)

    with open("universal_history_dana.pkl", "wb") as f:
        pkl.dump(universal_history, f)

    plt.figure()
    plt.plot(ep_lengths, label='Episode length')
    plt.legend()
    plt.title("Training Curve (episode steps)")
    plt.savefig("training_curve.png", dpi=200)
    plt.close()


# ------------------------------- Entry point -----------------------------------

if __name__ == '__main__':
    primes = np.array([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53])
    np.random.seed(2)
    params = {
        'plot': False,                     # set True to dump static GC plots too
        'animate_training': True,          # animation includes GC raster panel
        'save_file': "5000_res_dana.pkl",  # reservoir spikes cache
        'load_from_file': "5000_res_dana.pkl",  # set None to regenerate
        # MAZE_SIZE is auto-detected from Dana env; nothing to set here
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
        'env_path': None,     # if you pickled the env earlier, put filename here
        'max_steps': 1000,
        'episodes': 10,
    }
    run(params)
