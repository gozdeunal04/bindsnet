# pipeline_executor_5resized_like_v2.py
from __future__ import annotations

# --- stdlib ---
import os, sys, pickle as pkl
from itertools import count
import inspect

# --- third-party ---
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

# --- make parent folder importable (so Grid_Cells, Reservoir, STDP_Q_Learning resolve) ---
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# --- project modules in parent folder ---
from Grid_Cells import GC_Population
from STDP_Q_Learning import STDP_Q_Learning
from Reservoir import Reservoir

# --- env import (robust to file/class naming) ---
try:
    from D_Environment_resized import D_Environment_resized as EnvClass
except Exception:
    try:
        from D_Environment_resized import D_environment as EnvClass
    except Exception:
        from D_environment import D_environment as EnvClass  # final fallback


# ------------------ helpers (top-level) ------------------

def _load_grid_from_pkl(pkl_path: str) -> np.ndarray:
    """Load environment grid from a .pkl file (dict with 'map' or raw array)."""
    with open(pkl_path, "rb") as f:
        data = pkl.load(f)
    if isinstance(data, dict) and "map" in data:
        return np.array(data["map"])
    return np.array(data)


def _plot_env_step(env, ax, coords, q_table=None, state_behavior=None):
    """
    Try multiple plotting/rendering APIs so animation works regardless of env signature.
    """
    try:
        return env.plot(coords, q_table=q_table, ax=ax, state_behavior=state_behavior)
    except Exception:
        pass
    try:
        return env.plot(coords, q_table, ax)
    except Exception:
        pass
    try:
        return env.plot(coords)
    except Exception:
        pass
    try:
        return env.render(ax=ax, coords=coords)
    except Exception:
        pass
    try:
        return env.render(coords)
    except Exception:
        pass

    # fallback: draw something so the UI refreshes
    if ax is not None:
        ax.clear()
        ax.set_title("Env step (no compatible plot/render found)")
        ax.text(0.5, 0.5, f"pos={coords}", ha="center", va="center")
        ax.set_axis_off()
    else:
        sys.stdout.write(f"[plot] pos={coords}\n")

    plt.draw()
    return None


def generate_res_out_weights(in_size, out_size, sparsity, w_range):
    """Match v2 behavior: binary mask with 'sparsity' ones, scaled to wmax."""
    wmin, wmax = w_range
    w = np.zeros(in_size * out_size, dtype=np.float32)
    num_ones = int(round(sparsity * in_size * out_size))
    if num_ones > 0:
        w[:num_ones] = 1.0
        np.random.shuffle(w)
    w = (w * wmax).reshape(in_size, out_size)
    return w


# ------------------ main ------------------

def run(parameters: dict):
    # -------- Params --------
    PLOT = parameters['plot']
    ANIMATE_TRAINING = parameters['animate_training']
    SAVE_FILE = parameters['save_file']
    LOAD_FROM_FILE = parameters['load_from_file']
    MAZE_SIZE = parameters['maze_size']
    NUM_MODULES = parameters['num_modules']
    OFFSETS_PER_MODULE = parameters['offsets_per_module']
    SCALES = parameters['scales']
    GLOBAL_SCALE = parameters['global_scale']
    ROTATIONS = parameters['rotations']
    SHARPNESSES = parameters['sharpness']
    SIM_TIME = parameters['sim_time']

    EXC_SIZE = parameters['exc_size']
    INH_SIZE = parameters['inh_size']
    OUT_SIZE = parameters['out_size']
    HYPERPARAMS = parameters['hyperparams']
    RANGES = parameters['ranges']          # contains 'exc_out' etc.
    SPARSITIES = parameters['sparsities']  # in_exc, in_inh, exc_exc, exc_inh, inh_exc, inh_inh
    ALPHA = parameters['alpha']            # Q-learning LR
    GAMMA = parameters['gamma']            # Q discount
    DECAY = parameters['decay']            # synaptic decay (if used)
    LR = parameters['lr']                  # weight update LR
    TRACE_LENGTH = parameters['trace_length']
    ENV_PATH = parameters['env_path']
    MAX_STEPS = parameters['max_steps']
    NUM_EPISODES = parameters['episodes']

    # -------- Build environment from PKL (NEW map, inside run) --------
    grid = _load_grid_from_pkl(ENV_PATH)
    env = EnvClass(grid, TRACE_LENGTH)

    # ------ Reservoir weights (v2 signature expects explicit matrices) ------
        # ------ Reservoir weights (v2 explicit matrices) ------
    def make_sparse_matrix(rows, cols, sparsity, w_range):
        wmin, wmax = w_range
        nnz = int(round(sparsity * rows * cols))
        W = np.zeros((rows, cols), dtype=np.float32)
        if nnz > 0:
            idx = np.random.choice(rows * cols, size=nnz, replace=False)
            W.flat[idx] = np.random.uniform(wmin, wmax, size=nnz).astype(np.float32)
        return W

    in_size = EXC_SIZE + INH_SIZE
    W_in_exc  = make_sparse_matrix(in_size,  EXC_SIZE, SPARSITIES['in_exc'],  RANGES['in_exc'])
    W_in_inh  = make_sparse_matrix(in_size,  INH_SIZE, SPARSITIES['in_inh'],  RANGES['in_inh'])
    W_exc_exc = make_sparse_matrix(EXC_SIZE, EXC_SIZE, SPARSITIES['exc_exc'], RANGES['exc_exc'])
    W_exc_inh = make_sparse_matrix(EXC_SIZE, INH_SIZE, SPARSITIES['exc_inh'], RANGES['exc_inh'])
    W_inh_exc = make_sparse_matrix(INH_SIZE, EXC_SIZE, SPARSITIES['inh_exc'], RANGES['inh_exc'])
    W_inh_inh = make_sparse_matrix(INH_SIZE, INH_SIZE, SPARSITIES['inh_inh'], RANGES['inh_inh'])

    # -------- Reservoir (adaptive ctor matching) --------
    import inspect  # needed for signature introspection

    def _build_reservoir_adaptive(in_size, OUT_SIZE,
                                  W_in_exc, W_in_inh, W_exc_exc, W_exc_inh, W_inh_exc, W_inh_inh,
                                  HYPERPARAMS):
        sig = inspect.signature(Reservoir)
        params = [p for p in sig.parameters.values() if p.name != 'self']

        pool = {
            'in_size': in_size,
            'out_size': OUT_SIZE,          # some variants include this
            'w_in_exc': W_in_exc,
            'w_in_inh': W_in_inh,
            'w_exc_exc': W_exc_exc,
            'w_exc_inh': W_exc_inh,
            'w_inh_exc': W_inh_exc,
            'w_inh_inh': W_inh_inh,
            'hyper_params': HYPERPARAMS,   # many expect this (positional or kw-only)
        }

        args, kwargs = [], {}
        for p in params:
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
                if p.name in pool:
                    args.append(pool[p.name])
                elif p.default is inspect._empty:
                    raise TypeError(f"Cannot supply required Reservoir arg '{p.name}'. Signature: {sig}")
            elif p.kind == inspect.Parameter.KEYWORD_ONLY:
                if p.name in pool:
                    kwargs[p.name] = pool[p.name]
                elif p.default is inspect._empty:
                    raise TypeError(f"Cannot supply required keyword-only arg '{p.name}'. Signature: {sig}")

        return Reservoir(*args, **kwargs)

    res = _build_reservoir_adaptive(in_size, OUT_SIZE,
                                    W_in_exc, W_in_inh, W_exc_exc, W_exc_inh, W_inh_exc, W_inh_inh,
                                    HYPERPARAMS)

 


    # -------- Grid cells (v2 signature) --------
    gc_pop = GC_Population(NUM_MODULES, OFFSETS_PER_MODULE, GLOBAL_SCALE, SCALES, ROTATIONS, SHARPNESSES)

    # -------- Precompute reservoir spikes for each (i,j) --------
    height, width = grid.shape
    res_spike_trains = np.empty((height, width), dtype=object)
    for i in range(height):
        for j in range(width):
            gc_activity = gc_pop.activity((i, j))                  # shape: (in_size,)
            spikes = res.simulate(gc_activity, sim_time=SIM_TIME)  # expected: (in_size, SIM_TIME)
            res_spike_trains[i, j] = spikes


    # -------- Build model & initial weights (v2-like defaults) --------
    w_exc_out = generate_res_out_weights(
        EXC_SIZE + INH_SIZE,
        OUT_SIZE,
        sparsity=SPARSITIES['exc_out'],
        w_range=RANGES['exc_out']
    )
    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE), dtype=np.float32)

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
# ✅ KEEP this one (INSIDE run, after model = STDP_Q_Learning(...))
if ANIMATE_TRAINING:
    fig = plt.figure(figsize=(10, 5))
    try:
        plt.ion(); plt.show(block=False)
    except Exception:
        pass
    gs = gridspec.GridSpec(3, 3)
    maze_ax = fig.add_subplot(gs[0:3, -2:])
    weights_ax = fig.add_subplot(gs[0, 0])
    res_spikes_ax = fig.add_subplot(gs[1, 0])
    motor_spikes_ax = fig.add_subplot(gs[2, 0])


    # -------- Resets that tolerate different env APIs --------
def _reset_env(env, start_coords=None):
    try:
        res_ = env.reset(start_coords=start_coords) if start_coords is not None else env.reset()
    except TypeError:
        try:
            res_ = env.reset(start=start_coords) if start_coords is not None else env.reset()
        except TypeError:
            res_ = env.reset()
    if isinstance(res_, tuple):
        if len(res_) == 3:
            state_, coords_, info_ = res_
        elif len(res_) == 2:
            state_, coords_ = res_
            info_ = {}
        else:
            state_ = res_[0]
            coords_ = getattr(env, 'agent_pos', getattr(env, 'coords', None))
            info_ = {}
    else:
        state_ = res_
        coords_ = getattr(env, 'agent_pos', getattr(env, 'coords', None))
        info_ = {}
    return state_, coords_, info_

    # -------- One episode (v2-style) --------
def run_episode(animate=False, warmup=False, eps=1.0, decay=0.99):
    start_coords = None  # or set a tuple like (1, 5) for fixed starts
    state, coords, _ = _reset_env(env, start_coords=start_coords)
    history = []

    for t in count():
        # --- epsilon-greedy ---
        explore = eps > np.random.rand()
        if not warmup:
            action, out_spikes = model.select_action(state, SIM_TIME, explore)
        else:
            if explore:
                action = np.random.randint(model.num_actions)
            else:
                q_row = model.q_table.get(coords, None)
                action = int(np.argmax(q_row)) if q_row is not None else np.random.randint(model.num_actions)
            # mock output spikes for plotting during warmup
            out_spikes = state[:getattr(model, 'out_size', 0)] if hasattr(model, 'out_size') else state

        # --- env step ---
        new_state, reward, terminated, new_coords = env.step(action)

        # --- learning ---
        delta_Q = model.Q_Learning(coords, action, reward, new_coords)
        if not warmup:
            model.STDP_RL(np.sign(delta_Q), state, out_spikes, action)
            model.reset_state_variables()

        # --- animate ---
        # --- animate ---
        if animate and t > 0 and ANIMATE_TRAINING:
            weights_ax.clear(); res_spikes_ax.clear(); motor_spikes_ax.clear(); maze_ax.clear()
            model.plot_weights(ax=weights_ax)
            model.plot_spikes(ax=res_spikes_ax,   spikes=state,      title="Reservoir Spikes")
            model.plot_spikes(ax=motor_spikes_ax, spikes=out_spikes, title="Motor Spikes")
            _plot_env_step(env, maze_ax, coords, q_table=model.q_table, state_behavior=None)
            plt.tight_layout(); plt.pause(0.00001)

        # --- logging & bookkeeping ---
        eps *= decay
        history.append((coords, action, reward, new_coords, delta_Q))
        print(f"Step {t+1}/{MAX_STEPS} - Reward: {reward:.2f} - ΔQ {np.sign(delta_Q)} - exploring?: {explore} - ε={eps:.3f}")

        if terminated or t >= MAX_STEPS:
            print(f"Episode finished after {t+1} timesteps")
            break

        state = new_state
        coords = new_coords

    return history, eps

    # -------- Train model (warmup + train) --------
    print("Warming up Q-Table")
    universal_history = []
    ep_lengths = []

    eps0 = 1.0
    for episode in range(500):
        history, eps0 = run_episode(animate=False, warmup=True, eps=eps0, decay=0.999)
        ep_lengths.append(len(history))
        universal_history.append(history)

    print("Training model")
    epsilon = 0.1
    for episode in range(NUM_EPISODES):
        history, epsilon = run_episode(animate=ANIMATE_TRAINING, warmup=False, eps=epsilon, decay=0.99)
        ep_lengths.append(len(history))
        print(f"Episode {episode+1}/{NUM_EPISODES} - Steps: {len(history)}")
        universal_history.append(history)

    # -------- Save & plot --------
    with open("universal_history_10_10.pkl", "wb") as f:
        pkl.dump(universal_history, f)

    plt.figure()
    plt.plot(ep_lengths, label='Training Curve')
    plt.legend()
    plt.tight_layout()
    if PLOT:
        plt.show()
