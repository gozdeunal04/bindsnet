# pipeline_executor_5resized_like_v2.py
from __future__ import annotations

import os
import sys
import time
import pickle as pkl
from itertools import count
from typing import Tuple, Optional

import numpy as np
import torch

# -------- project imports --------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from STDP_Q_Learning import STDP_Q_Learning  # noqa: E402

# Try env variants
try:
    from D_Environment_resized import D_Environment_resized as EnvClass
except Exception:
    try:
        from D_Environment_resized import D_environment as EnvClass
    except Exception:
        from D_environment import D_environment as EnvClass


# ==================== tiny Tk canvas-based viewer (no matplotlib) ====================

class TkMazeViewer:
    """
    Minimal live viewer that draws your grid/agent/goal on a Tkinter Canvas.
    No matplotlib, so it never triggers the MacOSX backend.
    """
    def __init__(self, grid: np.ndarray, cell_px: int = 18, title: str = "Agent Training"):
        self.enabled = False
        self.trail_max = 200
        self._root = None
        self._canvas = None
        self._trail_ids = []
        self._agent_id = None
        self._goal_id = None
        self._cell_px = cell_px
        self._grid = grid.astype(np.int32)
        self._H, self._W = self._grid.shape

        try:
            import tkinter as tk  # noqa: WPS433
            self.tk = tk
        except Exception:
            # Tk not available; run headless
            self.tk = None
            return

        try:
            self._root = self.tk.Tk()
            self._root.title(title)
            w = self._W * self._cell_px
            h = self._H * self._cell_px
            self._canvas = self.tk.Canvas(self._root, width=w, height=h)
            self._canvas.pack()
            self._draw_static()
            self.enabled = True
        except Exception:
            # Any Tk init error -> headless
            self.tk = None
            self._root = None
            self._canvas = None
            self.enabled = False

    def _color_for_cell(self, v: int) -> str:
        # Simple palette: walls darker, free space light, goal highlighted
        if v in (2, 3, 9, 255):   # potential goal markers
            return "#ffd54f"
        if v == 1:                # wall
            return "#4f4f4f"
        return "#dcdcdc"          # empty

    def _draw_static(self):
        if not self.enabled:
            return
        self._canvas.delete("all")
        for r in range(self._H):
            for c in range(self._W):
                x0 = c * self._cell_px
                y0 = r * self._cell_px
                x1 = x0 + self._cell_px
                y1 = y0 + self._cell_px
                fill = self._color_for_cell(int(self._grid[r, c]))
                self._canvas.create_rectangle(x0, y0, x1, y1, fill=fill, outline="#a0a0a0")

    def set_goal(self, goal: Optional[Tuple[int, int]]):
        if not self.enabled:
            return
        if self._goal_id is not None:
            self._canvas.delete(self._goal_id)
            self._goal_id = None
        if goal is not None:
            r, c = goal
            cx = c * self._cell_px + self._cell_px // 2
            cy = r * self._cell_px + self._cell_px // 2
            s = int(self._cell_px * 0.45)
            # Draw star-ish polygon
            pts = [
                (cx, cy - s), (cx + s//3, cy - s//3),
                (cx + s, cy - s//3), (cx + s//3, cy + s//5),
                (cx + s//2, cy + s), (cx, cy + s//2),
                (cx - s//2, cy + s), (cx - s//3, cy + s//5),
                (cx - s, cy - s//3), (cx - s//3, cy - s//3)
            ]
            fl = []
            for (x, y) in pts:
                fl.extend([x, y])
            self._goal_id = self._canvas.create_polygon(*fl, fill="#ffeb3b", outline="#444444")

    def update(self, coords: Tuple[int, int], trail: list[Tuple[int, int]]):
        if not self.enabled:
            return
        # Agent
        r, c = coords
        cx = c * self._cell_px + self._cell_px // 2
        cy = r * self._cell_px + self._cell_px // 2
        rad = int(self._cell_px * 0.35)
        if self._agent_id is None:
            self._agent_id = self._canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad,
                                                      fill="#e53935", outline="#222222")
        else:
            self._canvas.coords(self._agent_id, cx - rad, cy - rad, cx + rad, cy + rad)

        # Trail (thin line segments)
        # Delete old trail
        for tid in self._trail_ids:
            self._canvas.delete(tid)
        self._trail_ids = []
        if trail:
            last = None
            for (tr, tc) in trail[-self.trail_max:]:
                if last is not None:
                    x0 = last[1] * self._cell_px + self._cell_px // 2
                    y0 = last[0] * self._cell_px + self._cell_px // 2
                    x1 = tc * self._cell_px + self._cell_px // 2
                    y1 = tr * self._cell_px + self._cell_px // 2
                    tid = self._canvas.create_line(x0, y0, x1, y1, width=2)
                    self._trail_ids.append(tid)
                last = (tr, tc)

        # Flush
        self._canvas.update_idletasks()
        self._canvas.update()

    def close(self):
        if self.enabled and self._root is not None:
            try:
                self._root.destroy()
            except Exception:
                pass
        self.enabled = False


# ==================== helpers ====================

def _now() -> str:
    return f"[{time.time():.2f}s]"

def _load_grid_from_pkl(pkl_path: str) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        data = pkl.load(f)
    if isinstance(data, dict) and "map" in data:
        return np.array(data["map"])
    return np.array(data)

def _to_1d(x) -> np.ndarray:
    if x is None:
        return np.zeros(0, dtype=np.float32)
    if torch.is_tensor(x):
        x = x.detach().cpu().numpy()
    arr = np.asarray(x)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim == 0:
        return arr.reshape(1).astype(np.float32)
    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)
    return arr.reshape(-1).astype(np.float32)

def _pad_or_crop(vec: np.ndarray, target_len: int) -> np.ndarray:
    v = _to_1d(vec)
    L = int(target_len)
    if v.size < L:
        out = np.zeros(L, dtype=np.float32)
        out[:v.size] = v
        return out
    return v[:L] if v.size > L else v

def _poisson_code(rate_vec: np.ndarray, sim_time: int, max_rate: float, baseline: float) -> np.ndarray:
    """rate_vec in [0,1]; returns (sim_time, N) spikes (0/1) with 1 ms bins."""
    v = np.clip(rate_vec, 0.0, 1.0)
    lam = baseline + max_rate * v    # Hz
    p = np.clip(lam / 1000.0, 0.0, 1.0)
    rnd = np.random.rand(sim_time, v.size).astype(np.float32)
    return (rnd < p).astype(np.float32)

def generate_res_out_weights(in_size: int, out_size: int, sparsity: float, w_range: Tuple[float, float]) -> np.ndarray:
    wmin, wmax = w_range
    total = in_size * out_size
    k = int(round(sparsity * total))
    flat = np.zeros(total, dtype=np.float32)
    if k > 0:
        flat[:k] = 1.0
        np.random.shuffle(flat)
    W = (flat * wmax).reshape(in_size, out_size)
    # Boost initial drive so output layer actually spikes
    return (W * 1.8).astype(np.float32)

def _monkeypatch_stdp_rl(model: STDP_Q_Learning, in_size: int, out_size: int):
    """Robust STDP_RL using time-averaged pre/post, works with numpy/torch."""
    wmin = float(getattr(model, 'wmin', 0.0))
    wmax = float(getattr(model, 'wmax', 1.0))
    lr   = float(getattr(model, 'lr',  0.01))

    def new_stdp(reward_signal, presynaptic_activity, postsynaptic_activity, action):
        pre  = torch.as_tensor(_pad_or_crop(presynaptic_activity, in_size),  dtype=torch.float32).reshape(-1)
        post = torch.as_tensor(_pad_or_crop(postsynaptic_activity, out_size), dtype=torch.float32).reshape(-1)
        E = torch.outer(pre, post) * float(reward_signal) * lr

        W = getattr(model, 'w_exc_out', None)
        if isinstance(W, np.ndarray):
            W += E.detach().cpu().numpy()
            np.clip(W, wmin, wmax, out=W)
            return
        if torch.is_tensor(W):
            with torch.no_grad():
                W.add_(E)
                W.clamp_(wmin, wmax)
            return

        net = getattr(model, 'network', None)
        if net is not None:
            try:
                for (src, tgt), conn in net.connections.items():
                    if getattr(tgt, 'name', '').lower().startswith('output'):
                        with torch.no_grad():
                            conn.w.add_(E.T)
                            conn.w.clamp_(wmin, wmax)
                        return
            except Exception:
                pass

    model.STDP_RL = new_stdp

def _maybe_goal_from_env(env):
    for name in ("goal", "goal_pos", "goal_coords", "target", "target_pos", "terminal_state"):
        v = getattr(env, name, None)
        if isinstance(v, (tuple, list)) and len(v) == 2:
            return (int(v[0]), int(v[1]))
    return None

def _maybe_goal_from_grid(grid: np.ndarray):
    for c in (2, 3, 9, 255):
        loc = np.argwhere(grid == c)
        if loc.size > 0:
            r, cc = loc[0].tolist()
            return (int(r), int(cc))
    return None


# ==================== main ====================

def run(p: dict):
    # ---- knobs ----
    SAVE_FILE        = p.get('save_file', "agent_history.pkl")
    TRACE_LENGTH     = p.get('trace_length', 0)
    SIM_TIME         = int(p.get('sim_time', 300))
    MAX_STEPS        = int(p.get('max_steps', 2000))
    EPISODES         = int(p.get('episodes', 1))
    WARMUP_EP        = int(p.get('warmup_episodes', 5))
    NUM_ACTIONS      = int(p.get('num_actions', 4))
    OUT_SIZE         = int(p.get('out_size', 16))
    ALPHA            = float(p.get('alpha', 0.01))
    GAMMA            = float(p.get('gamma', 0.99))
    DECAY            = float(p.get('decay', 0.5))
    LR               = float(p.get('lr', 0.01))
    RANGES           = p.get('ranges', {'exc_out': (0.0, 1.0)})
    SPARSITIES       = p.get('sparsities', {'exc_out': 0.45})
    ENV_PATH         = p['env_path']

    # Spike encoder knobs (stronger drive to avoid “no spikes”)
    MAX_RATE_HZ      = float(p.get('max_rate_hz', 220.0))
    BASELINE_HZ      = float(p.get('baseline_hz', 5.0))
    STATE_NORM       = float(p.get('state_norm', 1.0))

    # ---- env ----
    grid = _load_grid_from_pkl(ENV_PATH)
    env  = EnvClass(grid, TRACE_LENGTH)
    goal = _maybe_goal_from_env(env) or _maybe_goal_from_grid(grid)

    def _reset_env(start_coords=None):
        """Robust reset that always returns (state, coords, info)."""
        try:
            res_ = env.reset(start_coords=start_coords) if start_coords is not None else env.reset()
        except TypeError:
            try:
                res_ = env.reset(start=start_coords) if start_coords is not None else env.reset()
            except TypeError:
                res_ = env.reset()

        state_, coords_, info_ = None, None, {}

        if isinstance(res_, tuple):
            if len(res_) == 3:
                state_, coords_, info_ = res_
            elif len(res_) == 2:
                state_, coords_ = res_[0], res_[1]
            elif len(res_) >= 1:
                state_ = res_[0]
        else:
            state_ = res_

        if coords_ is None:
            coords_ = getattr(env, 'agent_pos', getattr(env, 'coords', None))
        if coords_ is None:
            coords_ = (0, 0)
        return state_, coords_, info_

    # probe state
    s0, c0, _ = _reset_env(None)
    s0v = _to_1d(s0)
    USE_COORD_FEATURES = (s0v.size == 0)
    H, W = grid.shape
    COORD_DIM = H * W

    # ---- model ----
    init_in_size = COORD_DIM if USE_COORD_FEATURES else max(1, s0v.size)
    w_exc_out = generate_res_out_weights(init_in_size, OUT_SIZE,
                                         sparsity=SPARSITIES.get('exc_out', 0.45),
                                         w_range=RANGES.get('exc_out', (0.0, 1.0)))
    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE), dtype=np.float32)

    DEFAULT_HYPER = {
        "exc_refrac": 1, "exc_reset": -64, "exc_tc_decay": 20, "exc_tc_theta_decay": 10_000,
        "exc_theta_plus": 0, "exc_thresh": -49,
        "inh_refrac": 1, "inh_reset": -64, "inh_tc_decay": 10_000, "inh_tc_theta_decay": 10_000,
        "inh_theta_plus": 0, "inh_thresh": -60,
        "refrac_out": 0, "reset_out": -64, "tc_decay_out": 10, "tc_theta_decay_out": 5_000,
        "theta_plus_out": 0, "thresh_out": -60,
    }
    HYPER = {**DEFAULT_HYPER, **p.get('hyperparams', {})}

    model = STDP_Q_Learning(
        in_size=init_in_size,
        out_size=OUT_SIZE,
        w_exc_out=w_exc_out,
        w_out_out=w_out_out,
        exploration=1,
        alpha=ALPHA, gamma=GAMMA, num_actions=NUM_ACTIONS,
        wmin=RANGES.get('exc_out', (0.0, 1.0))[0],
        wmax=RANGES.get('exc_out', (0.0, 1.0))[1],
        decay=DECAY, lr=LR,
        hyper_params=HYPER,
    )

    # actual input layer size from built network
    try:
        INPUT_N = int(model.network.layers['input'].n)
    except Exception:
        INPUT_N = init_in_size

    # If mismatch, resize w_exc_out so STDP can work without errors.
    if INPUT_N != w_exc_out.shape[0]:
        w_new = generate_res_out_weights(INPUT_N, OUT_SIZE,
                                         sparsity=SPARSITIES.get('exc_out', 0.45),
                                         w_range=RANGES.get('exc_out', (0.0, 1.0)))
        try:
            model.w_exc_out = w_new
        except Exception:
            pass

    _monkeypatch_stdp_rl(model, INPUT_N, OUT_SIZE)

    # ---- features → rates ----
    def _featurize(state, coords) -> np.ndarray:
        if USE_COORD_FEATURES or state is None or _to_1d(state).size == 0:
            r, c = int(coords[0]), int(coords[1])
            idx = r * W + c
            v = np.zeros(INPUT_N, dtype=np.float32)
            if 0 <= idx < INPUT_N:
                v[idx] = 1.0
            return v
        raw = _to_1d(state) / max(1e-6, STATE_NORM)
        return _pad_or_crop(raw, INPUT_N)

    # ---- viewer ----
    viewer = TkMazeViewer(grid, cell_px=22, title="Agent Training (Tk)")
    viewer.set_goal(_maybe_goal_from_grid(grid))

    def draw(coords, trail):
        if viewer.enabled:
            viewer.update(coords, trail)

    # ---- robust env.step wrapper ----
    def _env_step(action):
        out = env.step(action)
        # patterns: (state, reward, done, coords) OR gym: (obs,reward,terminated,truncated,info)
        if isinstance(out, tuple):
            if len(out) >= 4:
                new_state, reward = out[0], float(out[1])
                candidates = out[2:]
                terminated = False
                new_coords = None
                for v in candidates:
                    if isinstance(v, (bool, np.bool_)):
                        terminated = terminated or bool(v)
                    elif isinstance(v, (tuple, list)) and len(v) == 2:
                        new_coords = (int(v[0]), int(v[1]))
                if new_coords is None:
                    new_coords = getattr(env, 'agent_pos', getattr(env, 'coords', None))
                return new_state, reward, bool(terminated), new_coords
            elif len(out) == 3:
                new_state, reward, done = out
                new_coords = getattr(env, 'agent_pos', getattr(env, 'coords', None))
                return new_state, float(reward), bool(done), new_coords
            elif len(out) == 2:
                new_state, reward = out
                new_coords = getattr(env, 'agent_pos', getattr(env, 'coords', None))
                return new_state, float(reward), False, new_coords
            else:
                new_state = out[0]
                reward = 0.0
                new_coords = getattr(env, 'agent_pos', getattr(env, 'coords', None))
                return new_state, float(reward), False, new_coords
        return out, 0.0, False, getattr(env, 'agent_pos', getattr(env, 'coords', None))

    # ---- episode loop ----
    def run_episode(animate=True, warmup=False, eps=1.0, decay=0.99):
        state, coords, _ = _reset_env(None)
        history = []; trail = [coords]

        for t in count():
            # feature vector -> spikes (SIM_TIME, INPUT_N)
            feat = _featurize(state, coords)
            in_spikes = _poisson_code(feat, SIM_TIME, MAX_RATE_HZ, BASELINE_HZ)

            # epsilon controls STDP_Q_Learning's internal explore flag
            explore = (np.random.rand() < eps)

            # Use BindsNET select_action
            try:
                action, out_spikes = model.select_action(in_spikes, SIM_TIME, explore)
                out_spikes = np.asarray(out_spikes)
                if out_spikes.ndim == 1:
                    out_spikes = out_spikes.reshape(1, -1)
                if out_spikes.shape[-1] != OUT_SIZE:
                    pad = np.zeros((out_spikes.shape[0], OUT_SIZE), dtype=np.float32)
                    m = min(OUT_SIZE, out_spikes.shape[-1]); pad[:, :m] = out_spikes[:, :m]
                    out_spikes = pad
            except Exception as e:
                # Robust fallback: ε-greedy when exploring, otherwise argmax from Q-table
                print(f"[warn] select_action failed: {e}. Falling back to ε/argmax.")
                if explore:
                    action = np.random.randint(NUM_ACTIONS)
                else:
                    qrow = getattr(model, 'q_table', {}).get(coords, np.zeros(NUM_ACTIONS, dtype=np.float32))
                    action = int(np.argmax(qrow))
                out_spikes = np.zeros((SIM_TIME, OUT_SIZE), dtype=np.float32)
                units_per = max(1, OUT_SIZE // NUM_ACTIONS)
                out_spikes[:, action*units_per:(action+1)*units_per] = 1.0

            # env step
            new_state, reward, terminated, new_coords = _env_step(action)

            # Q learning
            delta_Q = model.Q_Learning(coords, action, reward, new_coords)

            # STDP with time-averaged pre/post (skip during warmup)
            if not warmup:
                pre_vec  = in_spikes.mean(axis=0) if in_spikes.size else np.zeros(INPUT_N, dtype=np.float32)
                post_vec = out_spikes.mean(axis=0) if out_spikes.size else np.zeros(OUT_SIZE, dtype=np.float32)
                reward_signal = float(np.sign(delta_Q))
                model.STDP_RL(reward_signal, pre_vec, post_vec, action)
                if hasattr(model, "reset_state_variables"):
                    try: model.reset_state_variables()
                    except Exception: pass

            # viz + history
            history.append((coords, action, reward, new_coords, bool(terminated)))
            if animate:
                draw(coords, trail)

            # logging & termination
            eps *= decay
            if ((t % 5) == 0) or terminated or (t+1) >= MAX_STEPS:
                dq = float(np.sign(delta_Q))
                print(f"Step {t+1}/{MAX_STEPS} - Reward: {reward:.2f} - ΔQ {dq} - exploring?: {explore} - ε={eps:.3f}")

            if terminated or (t+1) >= MAX_STEPS:
                print(f"Episode finished after {t+1} timesteps")
                break

            state, coords = new_state, (new_coords if new_coords is not None else coords)
            trail.append(coords)
            if len(trail) > 200:
                trail = trail[-200:]

        return history, eps

    # ---- train ----
    print("  warming up Q-table...")
    universal_history = []; ep_lengths = []
    eps_warm = 1.0
    for ep in range(WARMUP_EP):
        hist, eps_warm = run_episode(animate=False, warmup=True, eps=eps_warm, decay=0.999)
        ep_lengths.append(len(hist)); universal_history.append(hist)
        print(f"  warmup {ep+1} - steps: {len(hist)}")

    print(_now(), "Starting training episodes...")
    epsilon = 0.10
    for ep in range(EPISODES):
        hist, epsilon = run_episode(animate=True, warmup=False, eps=epsilon, decay=0.99)
        ep_lengths.append(len(hist)); universal_history.append(hist)
        print(f"Episode {ep+1}/{EPISODES} - Steps: {len(hist)}")

    # ---- save run history ----
    try:
        with open(SAVE_FILE, "wb") as f: pkl.dump(universal_history, f)
        print(f"[info] saved history to {SAVE_FILE}")
    except Exception as e:
        print(f"[warn] could not save history: {e}")

    # Close viewer
    try:
        viewer.close()
    except Exception:
        pass

    print(_now(), "Done.")


# ==================== entrypoint ====================

if __name__ == '__main__':
    default_env = os.path.join(os.path.dirname(__file__), "dana_map_resized_fixed.pkl")
    env_path = default_env if os.path.exists(default_env) else '/Users/gozdeunal/bindsnet/scripts/Chris/DQN/dana_map_resized_fixed.pkl'

    p = {
        'save_file': "agent_history.pkl",

        # env / sim
        'trace_length': 0,
        'sim_time': 300,                 # ms bins; spike train length
        'max_steps': 2000,
        'episodes': 1,
        'warmup_episodes': 5,

        # learning
        'alpha': 0.01, 'gamma': 0.99, 'decay': 0.5, 'lr': 0.01,
        'num_actions': 4,
        'out_size': 16,                  # must be >= num_actions

        # init weights
        'ranges':     {'exc_out': (0.0, 1.0)},
        'sparsities': {'exc_out': 0.45},

        # spikes encoder knobs (stronger to avoid “no spikes”)
        'max_rate_hz': 220.0,
        'baseline_hz': 5.0,
        'state_norm': 1.0,

        'env_path': env_path,
        'hyperparams': {
            # override here if needed, e.g. 'thresh_out': -62,
        },
    }

    # Example:
    # cd /Users/gozdeunal/bindsnet/scripts/Chris/DQN
    # /Users/gozdeunal/bindsnet/venv/bin/python pipeline_executor_5resized_like_v2.py
    run(p)
