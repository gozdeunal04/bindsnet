import pickle, numpy as np
from collections import defaultdict, Counter

QPATH = "saves/qtables/Qtable_global.pkl"

with open(QPATH, "rb") as f:
    Q = pickle.load(f)

# Group Q-vectors by path id (assumes key = (path, y, x, something...))
by_path = defaultdict(list)
for k, v in Q.items():
    p = int(k[0])
    by_path[p].append(np.asarray(v, float))

paths = sorted(by_path.keys())
print("Found paths:", paths)
print("States per path:", {p: len(by_path[p]) for p in paths})

# Motor vector per path: mean Q over states  -> shape (actions,)
M_meanQ = {p: np.mean(np.vstack(by_path[p]), axis=0) for p in paths}

# Alternative motor vector per path: action frequency (argmax) -> shape (actions,)
M_freq = {}
for p in paths:
    best = [int(np.argmax(v)) for v in by_path[p]]
    c = Counter(best)
    freq = np.array([c.get(a, 0) for a in range(len(M_meanQ[p]))], float)
    M_freq[p] = freq / (freq.sum() + 1e-12)

def cosine(a,b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return np.nan
    return float(np.dot(a,b) / (na*nb))

def mean_1_minus_cos(Mdict):
    out = {}
    for p in paths:
        ds = []
        for q in paths:
            if p == q: continue
            c = cosine(Mdict[p], Mdict[q])
            ds.append(1 - c)
        out[p] = float(np.mean(ds))
    return out

# Uniqueness scores in motor space
motor_unique_meanQ = mean_1_minus_cos(M_meanQ)
motor_unique_freq  = mean_1_minus_cos(M_freq)

def report(title, d, k=5):
    items = sorted(d.items(), key=lambda x: x[1], reverse=True)
    print(f"\n{title}")
    print("Most UNIQUE (largest mean(1-cos)):")
    for p,val in items[:k]:
        print(f"  P{p}: mean_dist={val:.4f}")
    print("\nMost REDUNDANT (smallest mean(1-cos)):")
    for p,val in items[-k:]:
        print(f"  P{p}: mean_dist={val:.4f}")

report("Motor uniqueness using MEAN-Q vectors", motor_unique_meanQ)
report("Motor uniqueness using ACTION-FREQUENCY vectors", motor_unique_freq)

# Pairwise extremes for MEAN-Q (usually best)
best_pair = None; best_cos = -1
worst_pair = None; worst_cos = 2
for i,p in enumerate(paths):
    for q in paths[i+1:]:
        c = cosine(M_meanQ[p], M_meanQ[q])
        if np.isnan(c): continue
        if c > best_cos:
            best_cos = c; best_pair = (p,q)
        if c < worst_cos:
            worst_cos = c; worst_pair = (p,q)

print("\nPairwise extremes (MEAN-Q motor cosine):")
print("Least similar pair:", worst_pair, "cos=", worst_cos)
print("Most similar pair :", best_pair,  "cos=", best_cos)

# Print the motor vectors too (helps interpret)
print("\nMean-Q vectors per path:")
for p in paths:
    print(f"P{p}: {M_meanQ[p]}")

print("\nAction-frequency per path (argmax counts normalized):")
for p in paths:
    print(f"P{p}: {M_freq[p]}")
