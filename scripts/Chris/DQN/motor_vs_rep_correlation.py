import pickle
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr, spearmanr

# ====== LOAD YOUR DATA ======
# EDIT THESE PATHS ONLY
rep_file = "saves/path_representations.pkl"   # dict: {path_id: vector}
q_file   = "saves/Q_by_path.pkl"               # dict: {path_id: Q_table}

with open(rep_file, "rb") as f:
    R = pickle.load(f)

with open(q_file, "rb") as f:
    Q = pickle.load(f)

paths = sorted(R.keys())

# ====== REPRESENTATION UNIQUENESS ======
rep_dist = {}
for p in paths:
    d = []
    for q in paths:
        if p == q: continue
        cos = cosine_similarity(R[p][None,:], R[q][None,:])[0,0]
        d.append(1 - cos)
    rep_dist[p] = np.mean(d)

# ====== MOTOR VECTOR PER PATH (mean Q) ======
M = {}
for p in paths:
    Qp = np.asarray(Q[p], float)     # (states, actions)
    M[p] = Qp.mean(axis=0)           # (actions,)

# ====== MOTOR DISSIMILARITY ======
motor_dist = {}
for p in paths:
    d = []
    for q in paths:
        if p == q: continue
        cos = cosine_similarity(M[p][None,:], M[q][None,:])[0,0]
        d.append(1 - cos)
    motor_dist[p] = np.mean(d)

# ====== CORRELATION ======
rep_vals = np.array([rep_dist[p] for p in paths])
mot_vals = np.array([motor_dist[p] for p in paths])

print("\nCorrelation between representation uniqueness and motor uniqueness:")
print("Pearson :", pearsonr(rep_vals, mot_vals))
print("Spearman:", spearmanr(rep_vals, mot_vals))

# ====== CHECK EXTREME PAIRS ======
pairs = [(7,14), (8,15)]   # EDIT if needed

print("\nExtreme pairs (motor cosine):")
for a,b in pairs:
    if a in M and b in M:
        cos = cosine_similarity(M[a][None,:], M[b][None,:])[0,0]
        print(f"P{a} vs P{b}: motor cosine = {cos:.3f}")
