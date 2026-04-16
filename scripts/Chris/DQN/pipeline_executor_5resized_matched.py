# pipeline_executor_5resized.py  (final with metrics & plots)
from __future__ import annotations
import argparse, pickle, json, os
import numpy as np
from itertools import count

# --- env import (robust to file/class naming) ---
try:
    from D_Environment_resized import D_Environment_resized as EnvClass
except Exception:
    try:
        from D_Environment_resized import D_environment as EnvClass
    except Exception:
        from D_environment import D_environment as EnvClass  # ultimate fallback

# --- Matplotlib (optional, gated) ---
_HAVE_MPL = False
try:
    import matplotlib
    try:
        matplotlib.use("MacOSX")  # switch to "TkAgg" if needed
    except Exception:
        pass
    import matplotlib.pyplot as plt
    _HAVE_MPL = True
    plt.ion()
except Exception:
    _HAVE_MPL = False

from STDP_Q_Learning import STDP_Q_Learning


# ------------------ CLI ------------------
DEFAULT_ENV_PATH = "/Users/gozdeunal/bindsnet/scripts/Chris/DQN/dana_map_resized_fixed.pkl"

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env_path", type=str, default=DEFAULT_ENV_PATH,
                   help=f"Path to environment map pickle (default: {DEFAULT_ENV_PATH})")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--exploration", type=float, default=1.0)
    p.add_argument("--decay", type=float, default=0.995)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--wmin", type=float, default=0.0)
    p.add_argument("--wmax", type=float, default=1.0)
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--warmup_episodes", type=int, default=1000)
    p.add_argument("--max_steps", type=int, default=256)
    p.add_argument("--trace_length", type=int, default=0)
    p.add_argument("--animate", action="store_true")
    p.add_argument("--animate_warmup", action="store_true")
    return vars(p.parse_args())


# ------------------ helpers ------------------
def _load_grid_from_pkl(pkl_path: str) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict) and "map" in data:
        return np.array(data["map"])
    return np.array(data)

def _get_hw(env) -> tuple[int, int]:
    if hasattr(env, "height") and hasattr(env, "width"):
        return int(env.height), int(env.width)
    if hasattr(env, "map"):
        h, w = env.map.shape
        return int(h), int(w)
    if hasattr(env, "shape") and callable(env.shape):
        h, w = env.shape()
        return int(h), int(w)
    raise AttributeError("Cannot determine (height,width) from env")

def _get_num_actions(env) -> int:
    return int(getattr(env, "num_actions", 4))

def _get_coords(env):
    if hasattr(env, "agent_coords"):
        return tuple(env.agent_coords)
    if hasattr(env, "agent_pos"):
        return tuple(env.agent_pos)
    if hasattr(env, "agent"):
        return tuple(env.agent)
    raise AttributeError("Env has no agent position")


# ------------------ model builder ------------------
def build_model(env, params: dict) -> STDP_Q_Learning:
    H, W = _get_hw(env)
    A = _get_num_actions(env)
    in_size, out_size = H * W, A

    wblock = params.get("w", {"exc_out": 0.2, "out_out": 0.0})
    w_exc_out = np.full((in_size, out_size), wblock.get("exc_out", 0.2), dtype=np.float32)
    w_out_out = np.full((out_size, out_size), wblock.get("out_out", 0.0), dtype=np.float32)

    hp = {
        "thresh_out":         1.0,
        "theta_plus_out":     0.05,
        "refrac_out":         2.0,
        "reset_out":          0.0,
        "tc_theta_decay_out": 1000.0,
        "tc_decay_out":       100.0,
    }
    hp.update(params.get("hyper_params", {}))

    return STDP_Q_Learning(
        in_size=in_size, out_size=out_size,
        w_exc_out=w_exc_out, w_out_out=w_out_out,
        exploration=params["exploration"], alpha=params["alpha"], gamma=params["gamma"],
        num_actions=A, wmin=params.get("wmin", 0.0), wmax=params.get("wmax", 1.0),
        decay=params.get("decay", 0.995), lr=params.get("lr", 0.01),
        hyper_params=hp,
    )


# ------------------ policy ------------------
def choose_action(model, coords, eps, H, W, A, q_table) -> int:
    if np.random.rand() < eps:
        return int(np.random.randint(A))
    if isinstance(q_table, dict) and (coords in q_table):
        return int(np.argmax(q_table[coords]))
    if isinstance(q_table, np.ndarray):
        sid = coords[0] * W + coords[1]
        if 0 <= sid < q_table.shape[0]:
            return int(np.nanargmax(q_table[sid]))
    return int(np.random.randint(A))


# ------------------ one episode ------------------
def run_episode(env, model, *, eps: float, decay: float, warmup: bool = False,
                max_steps: int = 1000, animate: bool = False):
    H, W = _get_hw(env)
    A = _get_num_actions(env)

    state = env.reset()
    coords = _get_coords(env)
    history = []
    total_reward = 0.0
    pos_count = 0
    neg_count = 0

    for t in count():
        q_table = getattr(model, "q_table", None)
        action = choose_action(model, coords, eps, H, W, A, q_table)

        if hasattr(model, "forward"):
            try:
                out_spikes = model.forward(state)
            except Exception:
                out_spikes = np.zeros(A)
        else:
            out_spikes = np.zeros(A)

        new_state, reward, done, new_coords = env.step(action)

        total_reward += float(reward)
        if reward > 0: pos_count += 1
        if reward < 0: neg_count += 1

        delta_Q = model.Q_Learning(coords, action, reward, new_coords)

        if hasattr(model, "STDP_RL") and not warmup:
            try:
                model.STDP_RL(np.sign(delta_Q), state, out_spikes, action)
            except Exception:
                pass

        if hasattr(model, "reset_state_variables"):
            model.reset_state_variables()

        eps = max(eps * decay, 0.1)
        history.append((coords, action, reward, new_coords))

        if animate and _HAVE_MPL:
            try:
                env.plot(title=f"Episode anim (t={t+1})")
                plt.pause(0.001)
            except Exception:
                pass

        state, coords = new_state, new_coords
        if done or (t + 1) >= max_steps:
            print(f"Terminal at step {t+1}, reward={reward}, total={total_reward}")
            break

    # success heuristic: last reward > 0
    success = 1 if (len(history) > 0 and history[-1][2] > 0) else 0
    return history, eps, total_reward, success, len(history), pos_count, neg_count


# ------------------ main ------------------
def run(params: dict):
    # ensure interactive if animating
    if _HAVE_MPL and (params.get("animate") or params.get("animate_warmup")):
        try: plt.ion()
        except Exception: pass

    grid = _load_grid_from_pkl(params["env_path"])
    env = EnvClass(grid, params.get("trace_length", 0))
    model = build_model(env, params)

    universal_history = []
    ep_lengths = []

    # --- metrics containers (train only) ---
    train_returns = []
    train_success = []
    train_steps = []
    train_pos = []
    train_neg = []

    # -------- Warm-up --------
    print("Warming up Q-Table")
    eps = 1.0
    for episode in range(params.get("warmup_episodes", 1000)):
        history, eps, ret, suc, steps, pos, neg = run_episode(
            env, model,
            eps=eps, decay=0.995, warmup=True,
            max_steps=params.get("max_steps", 256),
            animate=params.get("animate_warmup", False),
        )
        ep_lengths.append(len(history))
        universal_history.append(history)
        if (episode + 1) % 50 == 0:
            print(f"[Warmup] ep={episode+1:04d} len={steps} eps={eps:.3f}", flush=True)

    # -------- Training --------
    print("Training model")
    epsilon = 0.1
    for episode in range(params.get("episodes", 500)):
        history, epsilon, ret, suc, steps, pos, neg = run_episode(
            env, model,
            eps=epsilon, decay=params.get("decay", 0.995),
            warmup=False, max_steps=params.get("max_steps", 256),
            animate=params.get("animate", False),
        )
        ep_lengths.append(steps)
        universal_history.append(history)

        train_returns.append(ret)
        train_success.append(suc)
        train_steps.append(steps)
        train_pos.append(pos)
        train_neg.append(neg)

        # rolling success over last 100
        last100 = train_success[-100:] if len(train_success) >= 100 else train_success
        roll_succ = np.mean(last100) if last100 else 0.0

        print(f"[Train ] ep={episode+1:04d} len={steps} eps={epsilon:.3f} "
              f"return={ret:.2f} success={suc} roll_succ@100={roll_succ:.2f}", flush=True)

    # -------- Save artifacts --------
    with open("dana_training_history.pkl", "wb") as f:
        pickle.dump(universal_history, f)

    np.savez_compressed(
        "dana_metrics.npz",
        returns=np.array(train_returns, dtype=np.float32),
        success=np.array(train_success, dtype=np.int32),
        steps=np.array(train_steps, dtype=np.int32),
        pos_rewards=np.array(train_pos, dtype=np.int32),
        neg_rewards=np.array(train_neg, dtype=np.int32),
    )

    summary = {
        "episodes": int(params.get("episodes", 500)),
        "avg_return": float(np.mean(train_returns)) if train_returns else 0.0,
        "success_rate": float(np.mean(train_success)) if train_success else 0.0,
        "avg_steps": float(np.mean(train_steps)) if train_steps else 0.0,
        "total_pos_rewards": int(np.sum(train_pos)) if train_pos else 0,
        "total_neg_rewards": int(np.sum(train_neg)) if train_neg else 0,
    }
    with open("dana_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    # -------- Plots (PNG files) --------
    if _HAVE_MPL:
        try:
            # success rate curve (cumulative mean)
            sr = np.cumsum(train_success) / (np.arange(len(train_success)) + 1)
            plt.figure()
            plt.plot(sr)
            plt.title("Training Success Rate (cumulative)")
            plt.xlabel("Episode")
            plt.ylabel("Success Rate")
            plt.tight_layout()
            plt.savefig("metrics_success_rate.png", dpi=150)

            # returns
            plt.figure()
            plt.plot(train_returns)
            plt.title("Episode Return")
            plt.xlabel("Episode")
            plt.ylabel("Return")
            plt.tight_layout()
            plt.savefig("metrics_returns.png", dpi=150)

            # episode length
            plt.figure()
            plt.plot(train_steps)
            plt.title("Episode Length")
            plt.xlabel("Episode")
            plt.ylabel("Steps")
            plt.tight_layout()
            plt.savefig("metrics_ep_len.png", dpi=150)

            # final snapshot of env
            env.plot(title="Final snapshot")
            plt.savefig("dana_final.png", dpi=150)
            if params.get("animate") or params.get("animate_warmup"):
                plt.pause(1.0)
        except Exception:
            pass

    print("Done.")
    print(f" Summary: success_rate={summary['success_rate']:.2f} "
          f"avg_return={summary['avg_return']:.2f} avg_steps={summary['avg_steps']:.1f} "
          f"pos={summary['total_pos_rewards']} neg={summary['total_neg_rewards']}")


if __name__ == "__main__":
    params = parse_args()
    params["w"] = {"exc_out": 0.2, "out_out": 0.0}  # seed matrices
    run(params)
