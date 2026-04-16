import pickle
import numpy as np
import matplotlib.pyplot as plt
from itertools import count
from D_environment import D_environment
from STDP_Q_Learning import STDP_Q_Learning # This should point to your model class

def coord_to_input(coord, shape):
    height, width = shape
    y, x = coord
    index = y * width + x
    input_vector = np.zeros(height * width)
    input_vector[int(index)] = 1.0
    return input_vector





def run(p):
    # Extract parameters
    LOAD_FROM_FILE = p['load_from_file']
    SAVE_FILE = p['save_file']
    MAZE_SIZE = p['maze_size']
    SIM_TIME = p['sim_time']
    TRACE_LENGTH = p['trace_length']
    ENV_PATH = p['env_path']
    MAX_STEPS = p['max_steps']
    NUM_EPISODES = p['episodes']
    PLOT = p['plot']
    ANIMATE_TRAINING = p['animate_training']
    OUT_SIZE = p['out_size']
    ALPHA = p['alpha']
    GAMMA = p['gamma']
    DECAY = p['decay']
    LR = p['lr']
    HYPERPARAMS = p['hyperparams']
    RCV_SPAWN = p.get('rcv_spawn', None)
    TARGET_LOCATION = p.get('target_location', None)
    
    with open("dana_map.pkl", "rb") as f:
        env_data = pickle.load(f)

    overhead_map = env_data["map"]
    rcv_location = env_data["rcv_location"]
    target_location = env_data["target_location"]

    # Ensure the target is within map bounds
    map_height, map_width = overhead_map.shape
    ty, tx = target_location

    # If the target is outside map bounds, reset it to the bottom-right corner
    if ty >= map_height or tx >= map_width:
        print(f"Target out of bounds: {target_location} -> resetting to valid position.")
        target_location = (map_height - 1, map_width - 1)

    if target_location[0] >= overhead_map.shape[0] or target_location[1] >= overhead_map.shape[1]:
        target_location = (overhead_map.shape[0] - 1, overhead_map.shape[1] - 1)  # or any safe fixed point


    input_size = overhead_map.shape[0] * overhead_map.shape[1]  # Flattened 2D map

    w_exc_out = np.random.rand(input_size, OUT_SIZE) * 0.1


    overhead_map = env_data["map"]

    input_size = overhead_map.shape[0] * overhead_map.shape[1]  # Flattened 2D map

    w_exc_out = np.random.rand(input_size, OUT_SIZE) * 0.1

    w_out_out = np.zeros((OUT_SIZE, OUT_SIZE))

    model = STDP_Q_Learning(
        in_size=input_size,
        out_size=OUT_SIZE,
        w_exc_out=w_exc_out,
        w_out_out=w_out_out,
        exploration=1,
        alpha=ALPHA,
        gamma=GAMMA,
        num_actions=4,
        wmin=0,
        wmax=1,
        decay=DECAY,
        lr=LR,
        hyper_params=HYPERPARAMS,
    )

    env = D_environment(
        overhead_map=overhead_map,
        trace_length=TRACE_LENGTH,
        rcv_spawn=RCV_SPAWN,
        target_location=TARGET_LOCATION,
    )

    def run_episode(animate=False, warmup=False, eps=1.0, decay=0.99):
        coords = env.reset()
        state = coord_to_input(coords, overhead_map.shape)
        input_vector = state
        state_input = np.tile(input_vector, (SIM_TIME, 1))


        history = []
        MAX_STEPS = 500
        for t in range(MAX_STEPS):

            explore = eps > np.random.rand()
            if not warmup:
                action, out_spikes = model.select_action(state_input, SIM_TIME, explore)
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

            eps = max(eps * decay, 0.1)  # Keep some exploration
            history.append((coords, action, reward, new_coords, delta_Q))
            print(f"Step {t+1} - Reward: {reward:.2f} - Delta-Q {np.sign(delta_Q)} - explore: {explore} - eps: {eps:.3f}")

            if terminated or t >= MAX_STEPS:
                break
            state = new_state
            coords = new_coords
            if t % 50 == 0:
                print(f"Step {t}: Agent at {env.agent_pos}, Target at {env.target}")

        return history, eps


    print("Warming up Q-Table")
    universal_history = []
    ep_lengths = []
    for episode in range(100):
        history, eps = run_episode(warmup=True, eps=1.0, decay=0.995)
        ep_lengths.append(len(history))
        universal_history.append(history)

    print("Training model")
    epsilon = 0.1
    for episode in range(NUM_EPISODES):
        history, epsilon = run_episode(ANIMATE_TRAINING, eps=epsilon)
        ep_lengths.append(len(history))
        universal_history.append(history)

    with open("dana_training_history.pkl", "wb") as f:
        pickle.dump(universal_history, f)

    plt.plot(ep_lengths, label="Training Curve")
    plt.xlabel("Episode")
    plt.ylabel("Steps per Episode")
    plt.title("Learning Progress")
    plt.legend()
    plt.savefig("training_curve_dana_env.png", dpi=300)
    plt.show()


if __name__ == '__main__':
    primes = np.array([3, 5, 7, 11, 13, 17, 19, 23, 29])
    np.random.seed(2)
    p = {
        'plot': False,
        'animate_training': True,
        'save_file': "dana_map.pkl",
        'load_from_file': True,
        'maze_size': (7, 7),
        'num_modules': 5,
        'offsets_per_module': 3,
        'scales': primes,
        'global_scale': 0.25,
        'rotations': [0, np.pi/3, (np.pi/3)*2, np.pi],
        'sharpness': 1.25,
        'sim_time': 1000,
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
        'env_path': 'test_overhead_map_data.pkl',
        'max_steps': 1000,
        'episodes': 10,
    }
    run(p)