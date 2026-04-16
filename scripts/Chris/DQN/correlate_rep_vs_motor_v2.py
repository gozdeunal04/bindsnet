import os, pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from scipy.stats import pearsonr, spearmanr

SIM_FILES = [
    "saves/context_analysis/similarity_matrix_allpaths_rastercos.npy",
    "saves/context_analysis_posthoc/similarity_matrix_allpaths_rastercos.npy",
]
QPATH   = "saves/qtables/Qtable_global.pkl"
OUTDIR  = "saves/figs_motor"
os.makedirs(OUTDIR, exist_ok=True)

# pick the rep matrix with largest P
best = None
for f in SIM_FILES:
    try:
        S = np.load(f)
        if best is None or S.shape[0] > best[0].shape[0]:
            best = (S, f)
    except:
        pass

if best is None:
    raise SystemExit("No similarity_matrix_allpaths_rastercos.npy found/readable.")

S, used = best
P = S.shape[0]
print("Using rep similarity:", used, "shape=", S.shape)

if P < 3:
    raise SystemExit(f"Rep similarity has only {P} paths. Need >=3 for correlation.")

rep_unique = {}
for i in range(P):
    others = [j for j in range(P) if j != i]
    rep_unique[i] = float(np.mean(1.0 - S[i, others]))

# load motor info
with open(QPATH, "rb") as f:
    Q = pickle.load(f)

by_path = defaultdict(list)
for k, v in Q.items():
    p = int(k[0])
    by_path[p].append(np.asarray(v, float))

paths_motor = sorted(by_path.keys())
nA = len(next(iter(by_path.values()))[0])

M_freq = {}
for p in paths_motor:
    best = [int(np.argmax(v)) for v in by_path[p]]
    c = Counter(best)
    freq = np.array([c.get(a, 0) for a in range(nA)], float)
    M_freq[p] = freq / (freq.sum() + 1e-12)

def cosine(a,b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    return float(np.dot(a,b)/(na*nb))

motor_unique = {}
for p in paths_motor:
    ds = []
    for q in paths_motor:
        if p == q: continue
        ds.append(1.0 - cosine(M_freq[p], M_freq[q]))
    motor_unique[p] = float(np.mean(ds))

# overlap: rep indices are 0..P-1; motor paths are actual path IDs
common = sorted(set(range(P)).intersection(paths_motor))
print("Common paths:", common)

if len(common) < 3:
    raise SystemExit("Still too few overlapping paths. Your rep matrix and Qtable are from different runs.")

x = np.array([rep_unique[i] for i in common], float)
y = np.array([motor_unique[i] for i in common], float)

print("Pearson :", pearsonr(x,y))
print("Spearman:", spearmanr(x,y))

plt.figure(figsize=(5.8,4.6))
plt.scatter(x,y)
for idx,p in enumerate(common):
    plt.text(x[idx], y[idx], f"P{p}", fontsize=9)
plt.xlabel("Rep uniqueness: mean(1-cos)")
plt.ylabel("Motor uniqueness: mean(1-cos) of action-frequency")
plt.title("Rep uniqueness vs Motor uniqueness")
plt.tight_layout()
out = os.path.join(OUTDIR, "rep_vs_motor_scatter.png")
plt.savefig(out, dpi=200)
plt.close()
print("Saved:", out)
