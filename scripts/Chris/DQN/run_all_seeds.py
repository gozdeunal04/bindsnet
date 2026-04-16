import os
import pickle as pkl
import subprocess
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCRIPT_PATH = os.path.join(BASE_DIR, "V4analysis7maze2smallerversion.py")
PYTHON_PATH = "/home/gozde/miniconda3/envs/bindsnet310/bin/python"
SEEDS = [2]

ROBUSTNESS_DIR = os.path.join(BASE_DIR, "saves", "robustness")
os.makedirs(ROBUSTNESS_DIR, exist_ok=True)

# Force Python to use your LOCAL bindsnet repo first
env = os.environ.copy()
LOCAL_BINDSNET_REPO = "/home/gozde/bindsnet"
old_pp = env.get("PYTHONPATH", "")
env["PYTHONPATH"] = LOCAL_BINDSNET_REPO if not old_pp else LOCAL_BINDSNET_REPO + os.pathsep + old_pp

for seed in SEEDS:
    print("\n" + "=" * 60)
    print(f"RUNNING SEED {seed}")
    print("=" * 60)

    cmd = [PYTHON_PATH, SCRIPT_PATH, str(seed)]
    subprocess.run(cmd, check=True, env=env)

all_results = []

for seed in SEEDS:
    pth = os.path.join(ROBUSTNESS_DIR, f"seed_{seed:03d}_summary.pkl")
    if not os.path.exists(pth):
        print(f"[WARN] Missing summary for seed {seed}: {pth}")
        continue
    with open(pth, "rb") as f:
        all_results.append(pkl.load(f))

if not all_results:
    raise RuntimeError("No seed summaries found. Aggregation failed.")

success_rates = np.array([r["success_rate"] for r in all_results], dtype=float)
mean_steps = np.array([r["mean_steps"] for r in all_results], dtype=float)
std_steps = np.array([r["std_steps"] for r in all_results], dtype=float)
num_success = np.array([r["num_success"] for r in all_results], dtype=float)

grand_summary = {
    "seeds_requested": SEEDS,
    "n_seeds_completed": len(all_results),
    "mean_success_rate": float(np.mean(success_rates)),
    "std_success_rate": float(np.std(success_rates)),
    "mean_of_mean_steps": float(np.mean(mean_steps)),
    "std_of_mean_steps": float(np.std(mean_steps)),
    "mean_of_std_steps": float(np.mean(std_steps)),
    "mean_num_success": float(np.mean(num_success)),
    "std_num_success": float(np.std(num_success)),
    "all_results": all_results,
}

with open(os.path.join(ROBUSTNESS_DIR, "maze2_multiseed_summary.pkl"), "wb") as f:
    pkl.dump(grand_summary, f)

csv_path = os.path.join(ROBUSTNESS_DIR, "maze2_multiseed_summary.csv")
with open(csv_path, "w") as f:
    f.write("seed,success_rate,mean_steps,std_steps,num_success,n_tasks\n")
    for r in all_results:
        f.write(
            f"{r['seed']},{r['success_rate']},{r['mean_steps']},"
            f"{r['std_steps']},{r['num_success']},{r['n_tasks']}\n"
        )

print("\n" + "=" * 60)
print("[MULTI-SEED SUMMARY]")
print(f"n_seeds_completed = {grand_summary['n_seeds_completed']}")
print(f"success_rate = {grand_summary['mean_success_rate']:.4f} ± {grand_summary['std_success_rate']:.4f}")
print(f"mean_steps   = {grand_summary['mean_of_mean_steps']:.2f} ± {grand_summary['std_of_mean_steps']:.2f}")
print(f"num_success  = {grand_summary['mean_num_success']:.2f} ± {grand_summary['std_num_success']:.2f}")
print("=" * 60)