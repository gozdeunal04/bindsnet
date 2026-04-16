# v2D_environment6_full_fix4.py
# COMPLETE runner with BIO context + *strong* reward_trace guard using map shape & agent coords.

from collections import defaultdict
from itertools import count
import os, pickle as pkl
import numpy as np
import torch

# ---- Local modules ----
from Grid_Cells import GC_Population
from Reservoir import Reservoir
from STDP_Q_Learning import STDP_Q_Learning
import D_environmentnew3_differentq as dana_mod
from D_environmentnew3_differentq import (
    Maze_Environment as BaseMaze,
    Maze_Environment as DanaMaze,
    Grid_Cell_Maze_Environment,
)

# ---------------- Reward-trace hardening ----------------
def _get_map_hw(env_obj, rt=None):
    # Prefer env.map (y,x). Fallback to attributes, then rt.
    if hasattr(env_obj, "map") and isinstance(env_obj.map, np.ndarray) and env_obj.map.ndim >= 2:
        mh, mw = int(env_obj.map.shape[0]), int(env_obj.map.shape[1])
        return mh, mw
    h_attr = getattr(env_obj, "height", None)
    w_attr = getattr(env_obj, "width", None)
    if isinstance(h_attr, (int, np.integer)) and isinstance(w_attr, (int, np.integer)):
        return int(h_attr), int(w_attr)
    if isinstance(rt, np.ndarray) and rt.ndim == 2:
        return int(rt.shape[0]), int(rt.shape[1])
    return None, None

def _rebuild_rt(env_obj):
    try:
        rt = env_obj.calculate_reward_trace()
        if isinstance(rt, np.ndarray):
            env_obj.reward_trace = rt
            return True
    except Exception:
        pass
    return False

def _safe_rt_shape_by_coords(env_obj):
    """
    Make reward_trace indexable as reward_trace[self.agent_cell.coordinates].
    Strategy:
      - Prefer orientation (map_h, map_w).
      - Validate against agent coords; if OOB, transpose; if still OOB, rebuild & enforce map orientation.
    """
    rt = getattr(env_obj, "reward_trace", None)
    if not isinstance(rt, np.ndarray) or rt.ndim != 2:
        # Try to build it if missing
        if not _rebuild_rt(env_obj):
            return
        rt = env_obj.reward_trace

    map_h, map_w = _get_map_hw(env_obj, rt)
    if map_h and map_w:
        # If rt looks like (map_w,map_h), transpose to (map_h,map_w)
        if rt.shape == (map_w, map_h):
            env_obj.reward_trace = rt.T
            rt = env_obj.reward_trace

    coords = None
    try:
        if hasattr(env_obj, "agent_cell") and hasattr(env_obj.agent_cell, "coordinates"):
            coords = env_obj.agent_cell.coordinates
    except Exception:
        coords = None

    if isinstance(coords, (tuple, list)) and len(coords) == 2:
        r, c = int(coords[0]), int(coords[1])
        # If OOB, try transpose first
        if r < 0 or c < 0 or r >= rt.shape[0] or c >= rt.shape[1]:
            env_obj.reward_trace = rt.T
            rt = env_obj.reward_trace
            # If still OOB, rebuild to (map_h,map_w) and hope coords match (y,x)
            if r < 0 or c < 0 or r >= rt.shape[0] or c >= rt.shape[1]:
                if _rebuild_rt(env_obj):
                    rt = env_obj.reward_trace
                    if map_h and map_w and rt.shape == (map_w, map_h):
                        env_obj.reward_trace = rt.T

def _patch_calc_and_goal():
    # Make calculate_reward_trace return (map_h,map_w) Manhattan map by default.
    if hasattr(BaseMaze, "calculate_reward_trace"):
        _orig_calc = BaseMaze.calculate_reward_trace
        def _calc(self, *a, **k):
            mh, mw = _get_map_hw(self)
            if mh and mw:
                gy, gx = getattr(self, "goal", (None, None))
                if gy is None or gx is None:
                    return np.zeros((mh, mw), dtype=float)
                y_idx = np.arange(mh)[:, None]
                x_idx = np.arange(mw)[None, :]
                return (np.abs(gy - y_idx) + np.abs(gx - x_idx)).astype(float)
            tmp = _orig_calc(self, *a, **k)
            if isinstance(tmp, np.ndarray) and mh and mw and tmp.shape == (mw, mh):
                return tmp.T
            return tmp
        BaseMaze.calculate_reward_trace = _calc

    if hasattr(BaseMaze, "set_goal"):
        _orig_goal = BaseMaze.set_goal
        def _set_goal(self, goal_coords):
            try:
                self.goal = goal_coords
                self.reward_trace = self.calculate_reward_trace()
                _safe_rt_shape_by_coords(self)
            except Exception:
                _orig_goal(self, goal_coords)
                _safe_rt_shape_by_coords(self)
        BaseMaze.set_goal = _set_goal

def _patch_step_on_base_and_dana():
    if hasattr(BaseMaze, "step"):
        _orig_step_base = BaseMaze.step
        def _step_base(self, action):
            _safe_rt_shape_by_coords(self)
            return _orig_step_base(self, action)
        BaseMaze.step = _step_base

    if hasattr(DanaMaze, "step"):
        _orig_step_dana = DanaMaze.step
        def _step_dana(self, action):
            _safe_rt_shape_by_coords(self)
            return _orig_step_dana(self, action)
        DanaMaze.step = _step_dana

def _patch_gcm_env_init():
    if hasattr(Grid_Cell_Maze_Environment, "__init__"):
        _orig_init = Grid_Cell_Maze_Environment.__init__
        def _init(self, *args, **kwargs):
            try:
                _orig_init(self, *args, **kwargs)
            except AttributeError:
                load_from = kwargs.get("load_from", None)
                if load_from and os.path.exists(load_from):
                    with open(load_from, "rb") as f:
                        obj_data = pkl.load(f)
                    if isinstance(obj_data, dict):
                        self.__dict__.update(obj_data)
                    elif hasattr(obj_data, "__dict__"):
                        self.__dict__.update(obj_data.__dict__)
                    else:
                        raise
                if hasattr(self, "map"):
                    self.height, self.width = int(self.map.shape[0]), int(self.map.shape[1])
                for k,v in kwargs.items():
                    if k not in ("self","args"): setattr(self, k, v)
        Grid_Cell_Maze_Environment.__init__ = _init

# Install patches
_patch_calc_and_goal()
_patch_step_on_base_and_dana()
_patch_gcm_env_init()

# ---------------- BIO defaults ----------------
BIO_DEFAULTS = {'size_per_context': 16, 'rate_hz': 20.0, 'seed': 7, 'pattern': 'poisson', 'duty_cycle_ms': 10}

# ---------------- Runner ----------------
def run(parameters: dict):
    # Unpack
    SIM_T     = parameters['sim_time']
    EXC_SIZE  = parameters['exc_size']
    INH_SIZE  = parameters['inh_size']
    OUT_SIZE  = parameters['out_size']
    HYP       = parameters['hyperparams']
    SPARS     = parameters['sparsities']
    RANGES    = parameters['ranges']
    ALPHA     = parameters['alpha']
    GAMMA     = parameters['gamma']
    DECAY     = parameters['decay']
    LR        = parameters['lr']
    TRACE_LEN = parameters['trace_length']
    ENV_PATH  = parameters['env_path']
    MAX_STEPS = parameters['max_steps']
    EPISODES  = parameters['episodes']
    TASKS     = parameters.get('tasks', [((0,5),(11,2))])
    NUM_ACT   = parameters.get('num_actions',4)
    TRAIN_DEC = float(parameters.get('train_decay', 0.995))
    EPS_FLOOR = float(parameters.get('train_eps_floor', 0.05))
    WARM_EPS  = int(parameters.get('warmup_eps', 10))
    WARM_DEC  = float(parameters.get('warmup_decay', 0.995))
    STEP_PEN  = float(parameters.get('step_penalty', -0.20))
    GOAL_BON  = float(parameters.get('goal_reward_bonus', 1.0))

    gc_cfg = dict(
        num_modules=parameters['num_modules'],
        offsets_per_module=parameters['offsets_per_module'],
        global_scale=parameters['global_scale'],
        scales=parameters['scales'],
        rotations=parameters['rotations'],
        sharpness=parameters['sharpness'],
    )

    os.makedirs("saves", exist_ok=True)

    # Maze size
    probe = DanaMaze(width=8, height=12, trace_length=TRACE_LEN)
    width, height = probe.width, probe.height

    # Build GC activity
    gc_pop = GC_Population(gc_cfg['num_modules'], gc_cfg['offsets_per_module'],
                           gc_cfg['global_scale'], gc_cfg['scales'],
                           gc_cfg['rotations'], gc_cfg['sharpness'])
    gc_activity = np.zeros((width, height, gc_pop.n_cells))
    for x in range(width):
        for y in range(height):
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

    gc_spike_trains = spike_train_generator(gc_activity, sim_time=SIM_T, max_firing_rates=gc_pop.max_firing_rates)

    # Reservoir wiring helpers
    def gen(in_size, out_size, sparsity, w_range, negate=False):
        _wmin, wmax = w_range
        w = np.zeros(in_size * out_size)
        n = int(sparsity * in_size * out_size)
        if n > 0:
            w[:n] = 1; np.random.shuffle(w); w *= wmax
        w = w.reshape(in_size, out_size)
        return -w if negate else w

    n_cells = gc_pop.n_cells
    w_in_exc = gen(n_cells, EXC_SIZE, SPARS['in_exc'], RANGES['in_exc'])
    w_in_inh = gen(n_cells, INH_SIZE, SPARS['in_inh'], RANGES['in_inh'])
    w_exc_exc = gen(EXC_SIZE, EXC_SIZE, SPARS['exc_exc'], RANGES['exc_exc'])
    w_exc_inh = gen(EXC_SIZE, INH_SIZE, SPARS['exc_inh'], RANGES['exc_inh'])
    w_inh_exc = gen(INH_SIZE, EXC_SIZE, SPARS['inh_exc'], RANGES['inh_exc'], negate=True)
    w_inh_inh = gen(INH_SIZE, INH_SIZE, SPARS['inh_inh'], RANGES['inh_inh'], negate=True)

    res_spike_trains = torch.zeros(width, height, SIM_T, EXC_SIZE + INH_SIZE)
    try:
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
            hyper_params=parameters['hyperparams'],
        )
        for x in range(width):
            for y in range(height):
                gc_xy = gc_spike_trains[x, y]  # (n_cells, SIM_T)
                input_mat = np.asarray(gc_xy, dtype=np.float32)
                exc_spikes, inh_spikes = reservoir.get_spikes(input_mat, sim_time=SIM_T)
                if exc_spikes.dim()==3 and exc_spikes.size(1)==1: exc_spikes = exc_spikes.squeeze(1)
                if inh_spikes.dim()==3 and inh_spikes.size(1)==1: inh_spikes = inh_spikes.squeeze(1)
                if exc_spikes.dim()==3 and exc_spikes.size(0)==1 and exc_spikes.size(1)==SIM_T:
                    exc_spikes = exc_spikes.squeeze(0); inh_spikes = inh_spikes.squeeze(0)
                if exc_spikes.size(0)!=SIM_T and exc_spikes.size(1)==SIM_T:
                    exc_spikes = exc_spikes.transpose(0,1); inh_spikes = inh_spikes.transpose(0,1)
                res_spike_trains[x, y] = torch.cat((exc_spikes.to(torch.float32), inh_spikes.to(torch.float32)), dim=-1)
    except Exception as e:
        print(f"[MODEL] init failed; running Q-only: {e}")

    # Biological quadrant context neurons
    bio = parameters.get('bio', BIO_DEFAULTS)
    rng = np.random.RandomState(int(bio.get('seed', 7)))
    rate_hz = float(bio.get('rate_hz', 20.0))
    duty_ms = int(bio.get('duty_cycle_ms', 10))
    use_poisson = (str(bio.get('pattern','poisson')).lower()=='poisson')
    BIO_PER_CTX = int(bio.get('size_per_context', 16))
    BIO_TOTAL = 4 * BIO_PER_CTX

    def which_context(yx):
        y, x = yx
        ym, xm = height//2, width//2
        if y < ym and x < xm: return 0
        if y < ym and x >= xm: return 1
        if y >= ym and x < xm: return 2
        return 3

    bio_trains = torch.zeros(width, height, SIM_T, BIO_TOTAL, dtype=torch.float32)
    if use_poisson:
        p = min(1.0, rate_hz/1000.0)
    else:
        tonic_step = max(1, duty_ms)

    for x in range(width):
        for y in range(height):
            P = which_context((y,x))
            g0, g1 = P*BIO_PER_CTX, (P+1)*BIO_PER_CTX
            if use_poisson:
                spikes = rng.rand(SIM_T, BIO_PER_CTX) < p
                bio_trains[x, y, :, g0:g1] = torch.from_numpy(spikes.astype(np.float32))
            else:
                base = np.zeros((SIM_T, BIO_PER_CTX), dtype=np.float32)
                for n in range(BIO_PER_CTX):
                    phase = (n * (tonic_step//2)) % max(1, tonic_step)
                    base[phase::tonic_step, n] = 1.0
                bio_trains[x, y, :, g0:g1] = torch.from_numpy(base)

    state_spike_trains = torch.cat([res_spike_trains, bio_trains], dim=-1)

    # Env builder
    def build_env():
        return Grid_Cell_Maze_Environment(
            width=width,
            height=height,
            in_spikes=state_spike_trains,
            trace_length=TRACE_LEN,
            load_from=ENV_PATH,
        )

    # Readout
    IN_SIZE = EXC_SIZE + INH_SIZE + BIO_TOTAL
    def gen_out(in_size, out_size, sparsity, w_range):
        _wmin, wmax = w_range
        w = np.zeros(in_size * out_size)
        n = int(sparsity * in_size * out_size)
        if n > 0:
            w[:n] = 1; np.random.shuffle(w); w *= wmax
        return w.reshape(in_size, out_size)

    w_exc_out_init = gen_out(IN_SIZE, OUT_SIZE, parameters['sparsities']['exc_out'], parameters['ranges']['exc_out'])
    model = STDP_Q_Learning(
        in_size=IN_SIZE, out_size=OUT_SIZE,
        w_exc_out=w_exc_out_init, w_out_out=np.zeros((OUT_SIZE, OUT_SIZE)),
        exploration=1, alpha=ALPHA, gamma=GAMMA, num_actions=parameters.get('num_actions',4),
        wmin=parameters['ranges']['exc_out'][0], wmax=parameters['ranges']['exc_out'][1],
        decay=DECAY, lr=LR, hyper_params=parameters['hyperparams'],
    )
    if not hasattr(model, "num_actions"): model.num_actions = parameters.get('num_actions',4)
    if not hasattr(model, "out_size"):    model.out_size = OUT_SIZE

    def zeros4(): return np.zeros(4, dtype=float)

    # Episode
    def run_episode(env_local, start_yx, goal_yx, mode="train",
                    eps_start=0.2, decay=0.995, eps_floor=0.05):
        # reset
        try:
            state_t, coords_yx, _ = env_local.reset(start_coords=start_yx, goal_coords=goal_yx)
        except TypeError:
            state_t, coords_yx, _ = env_local.reset(start_coords=start_yx)

        # Normalize reward_trace before first step
        _safe_rt_shape_by_coords(env_local)

        eps=float(eps_start); steps=0; out_spikes=None
        for _ in count():
            explore = (np.random.rand() < eps)
            try:
                action, out_spikes = model.select_action(state_t, SIM_T, explore)
            except Exception:
                action = np.random.randint(parameters.get('num_actions',4))
                out_spikes = torch.zeros(SIM_T, OUT_SIZE)
                grp = max(1, OUT_SIZE//parameters.get('num_actions',4)); a0,a1 = action*grp, min(OUT_SIZE,(action+1)*grp)
                out_spikes[-1, a0:a1] = 1

            if not torch.is_tensor(state_t):
                state_t = torch.as_tensor(state_t, dtype=torch.float32)
            if out_spikes is None or not torch.is_tensor(out_spikes):
                out_spikes = torch.zeros(SIM_T, OUT_SIZE)
                grp = max(1, OUT_SIZE//parameters.get('num_actions',4)); a0,a1 = action*grp, min(OUT_SIZE,(action+1)*grp)
                out_spikes[-1, a0:a1] = 1

            # guard before step
            _safe_rt_shape_by_coords(env_local)

            new_state_t, reward, terminated, new_coords_yx = env_local.step(action)
            steps += 1

            reward += STEP_PEN
            if terminated or (new_coords_yx == goal_yx):
                reward += GOAL_BON

            if mode == "warmup":
                _ = model.Q_Learning(coords_yx, action, reward, new_coords_yx)
            elif mode in ("train","eval_continue"):
                dQ = model.Q_Learning(coords_yx, action, reward, new_coords_yx)
                model.STDP_RL(int(np.sign(dQ)), state_t, out_spikes, action)
                model.reset_state_variables()
                eps = max(eps_floor, eps * decay)

            reached = (terminated or (new_coords_yx == goal_yx))
            if reached or steps >= MAX_STEPS:
                return steps, bool(reached), float(eps)
            state_t, coords_yx = new_state_t, new_coords_yx

    def run_block(task_start, task_goal, episodes, mode, eps_start, decay, eps_floor):
        env = build_env()
        if hasattr(env, "set_goal"):
            env.set_goal(task_goal)
        eps_carry = float(eps_start)
        for ep in range(episodes):
            _steps, _ok, eps_out = run_episode(env, task_start, task_goal, mode,
                                               eps_carry if mode!="warmup" else eps_start,
                                               decay, eps_floor)
            if mode == "warmup":
                eps_carry = max(eps_floor, float(eps_start) * (WARM_DEC ** (ep+1)))
            elif mode in ("train","eval_continue"):
                eps_carry = float(eps_out)
            else:
                eps_carry = float(eps_start)
        return eps_carry

    def save_w(path):
        W = model.weights.value if hasattr(model, "weights") and hasattr(model.weights, "value") else getattr(model, "w_exc_out", None)
        if isinstance(W, torch.Tensor): Wn = W.detach().cpu().numpy().astype(np.float32)
        else: Wn = np.asarray(W, dtype=np.float32) if W is not None else None
        if Wn is None: return False
        np.save(path, Wn); return True

    def load_w(path):
        if not os.path.exists(path): return False
        Wload = np.load(path)
        target = model.weights.value if hasattr(model, "weights") and hasattr(model, "weights") and hasattr(model.weights, "value") else getattr(model, "w_exc_out", None)
        if isinstance(target, torch.Tensor):
            if tuple(target.shape) != tuple(Wload.shape): return False
            target.data.copy_(torch.from_numpy(Wload.astype(np.float32))); return True
        if target is None: return False
        if np.shape(target) != np.shape(Wload): return False
        target[:] = Wload; return True

    def which_context(yx):
        y, x = yx
        ym, xm = height//2, width//2
        if y < ym and x < xm: return 0
        if y < ym and x >= xm: return 1
        if y >= ym and x < xm: return 2
        return 3

    print("\n================= TRAINING (by context P=0..3) =================")
    for (start_yx, goal_yx) in TASKS:
        P = which_context(start_yx)
        print(f"\n=== Training for P={P} start {start_yx} -> goal {goal_yx} ===")
        model.q_table = defaultdict(zeros4)

        if WARM_EPS > 0:
            print(f"[WARMUP] {WARM_EPS} episodes (Q-only; ε constant in-episode; decays between episodes) P={P}")
            _ = run_block(start_yx, goal_yx, WARM_EPS, "warmup", 1.0, WARM_DEC, 0.05)

        eps_carry = run_block(start_yx, goal_yx, EPISODES, "train", 0.2, TRAIN_DEC, EPS_FLOOR)
        print(f"[TRAIN] carried epsilon into eval: eps_carry_train={eps_carry:.4f} P={P}")

        sy, sx = start_yx; gy, gx = goal_yx
        wpath = f"saves/weights_reservoir_to_out_P{P}_s{sy}_{sx}__g{gy}_{gx}.npy"
        if save_w(wpath):
            _ = load_w(wpath)

        print("\n================= EVAL RUN (continue-learning) =================")
        _ = run_block(start_yx, goal_yx, 1, "eval_continue", eps_carry, TRAIN_DEC, EPS_FLOOR)

# ------------------------------- Entry ----------------------------------
if __name__ == '__main__':
    primes = np.array([3,5,7,11,13,17,19,23,29,31,37,41,43,47,53])
    np.random.seed(2)
    params = {
        'num_modules': 5, 'offsets_per_module': 3, 'scales': primes, 'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi], 'sharpness': 1.25,
        'sim_time': 1800, 'exc_size': 1200, 'inh_size': 1, 'out_size': 100*4,
        'hyperparams': {"exc_refrac": 1, "exc_reset": -64, "exc_tc_decay": 20, "exc_tc_decay_out": 20,
                        "exc_tc_theta_decay": 10_000, "exc_theta_plus": 0, "exc_thresh": -49,
                        "inh_refrac": 1, "inh_reset": -64, "inh_tc_decay": 10_000,
                        "inh_tc_theta_decay": 10_000, "inh_theta_plus": 0, "inh_thresh": -60,
                        "refrac_out": 0, "reset_out": -64, "tc_decay_out": 20,
                        "tc_theta_decay_out": 10_000, "theta_plus_out": 0, "thresh_out": -49},
        'ranges': {'in_exc': (0, 6.5), 'in_inh': (0, 1), 'exc_exc': (0, 1), 'exc_inh': (0, 1),
                   'inh_exc': (-1, 0), 'inh_inh': (-1, 0), 'exc_out': (0, 1), 'out_out': (-1, -1)},
        'sparsities': {'in_exc': 0.12, 'in_inh': 0.0, 'exc_exc': 0.0, 'exc_inh': 0.0,
                       'inh_exc': 0.0, 'inh_inh': 0.0, 'exc_out': 0.25, 'out_out': 0.0},
        'alpha': 0.05, 'gamma': 0.99, 'decay': 0.5, 'lr': 0.05, 'trace_length': 0,
        'env_path': 'dana_map_semantic_12x8v2.pkl', 'max_steps': 500, 'episodes': 10,
        'tasks': [((0, 5), (11, 2)), ((11, 2), (0, 5)), ((9, 3), (2, 7))],
        'train_decay': 0.995, 'train_eps_floor': 0.05, 'warmup_eps': 10, 'warmup_decay': 0.995,
        'step_penalty': -0.20, 'goal_reward_bonus': 1.0, 'num_actions': 4,
        'bio': {'size_per_context': 16, 'rate_hz': 20.0, 'seed': 7, 'pattern': 'poisson', 'duty_cycle_ms': 10},
    }
    run(params)
