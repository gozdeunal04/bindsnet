import os, pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
from scipy.stats import pearsonr, spearmanr

# --- INPUTS ---
SIM_NPY = "saves/context_analysis_posthoc/similarity_matrix_allpaths_rastercos.npy"
QPATH   = "saves/qtables/Qtable_global.pkl"
OUTDIR  = "saves/figs_motor"
os.makedirs(OUTDIR, exist_ok=True)

# --- LOAD rep similarity matrix (cos) ---
S = np.load(SIM_NPY)  # shape (P,P), cosine similarity
P = S.shape[0]
paths_rep = list(range(P))

# rep uniqueness per path = mean(1 - cos) vs others
rep_unique = {}
for i in range(P):
    others = [j for j in range(P) if j != i]
    rep_unique[i] = float(np.mean(1.0 - S[i, others]))

# extremes in rep space
best_pair = None; best_cos = -1
worst_pair = None; worst_cos = 2
for i in range(P):
    for j in range(i+1, P):
        c = float(S[i,j])
        if c > best_cos:
            best_cos = c; best_pair = (i,j)
        if c < worst_cos:
            worst_cos = c; worst_pair = (i,j)

print("\nREP space (from similarity_matrix_allpaths_rastercos.npy)")
print("Least similar pair:", worst_pair, "cos=", worst_cos)
print("Most similar pair :", best_pair,  "cos=", best_cos)

# --- LOAD Qtable_global and compute motor uniqueness (ACTION-FREQUENCY) ---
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
    if na == 0 or nb == 0: return np.nan
    return float(np.dot(a,b)/(na*nb))

motor_unique = {}
for p in paths_motor:
    ds = []
    for q in paths_motor:
        if p == q: continue
        ds.append(1.0 - cosine(M_freq[p], M_freq[q]))
    motor_unique[p] = float(np.mean(ds))

# --- ALIGN path indices between rep matrix and motor dict ---
# Assume rep matrix index i corresponds to Pi (0..P-1). We'll only use overlap.
common = sorted(set(paths_rep).intersection(paths_motor))
if len(common) < 3:
    print("\nERROR: Too few overlapping path indices between rep-matrix and Qtable_global.")
    print("rep indices:", paths_rep)
    print("motor paths :", paths_motor)
    raise SystemExit(1)

x = np.array([rep_unique[i] for i in common], float)
y = np.array([motor_unique[i] for i in common], float)

print("\nOverlapping paths used:", [f"P{i}" for i in common])
print("Pearson  (rep_unique vs motor_unique):", pearsonr(x,y))
print("Spearman (rep_unique vs motor_unique):", spearmanr(x,y))

# --- Plot scatter ---
plt.figure(figsize=(5.8, 4.6))
plt.scatter(x, y)
for i,pi in enumerate(common):
    plt.text(x[i], y[i], f"P{pi}", fontsize=9)

plt.xlabel("Rep uniqueness: mean(1 - cosine) vs other paths")
plt.ylabel("Motor uniqueness: mean(1 - cosine) of action-frequency")
plt.title("Rep uniqueness vs Motor uniqueness (per path)")
plt.tight_layout()
out = os.path.join(OUTDIR, "rep_vs_motor_scatter.png")
plt.savefig(out, dpi=200)
plt.close()

print("\nSaved:", out)

# --- Also print ranked lists for quick reading ---
def topk(d, k=5, reverse=True):
    items = sorted(d.items(), key=lambda kv: kv[1], reverse=reverse)
    return items[:k]

print("\nRep MOST unique:", [f"P{i}:{v:.4f}" for i,v in topk(rep_unique,5,True)])
print("Rep MOST redundant:", [f"P{i}:{v:.4f}" for i,v in topk(rep_unique,5,False)])

print("\nMotor MOST unique (freq):", [f"P{i}:{v:.4f}" for i,v in topk(motor_unique,5,True)])
print("Motor MOST redundant (freq):", [f"P{i}:{v:.4f}" for i,v in topk(motor_unique,5,False)])
