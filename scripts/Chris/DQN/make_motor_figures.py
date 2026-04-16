import os, pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

QPATH = "saves/qtables/Qtable_global.pkl"
OUTDIR = "saves/figs_motor"
os.makedirs(OUTDIR, exist_ok=True)

with open(QPATH, "rb") as f:
    Q = pickle.load(f)

# Group Q-vectors by path id (assumes key[0] = path)
by_path = defaultdict(list)
for k, v in Q.items():
    p = int(k[0])
    by_path[p].append(np.asarray(v, float))

paths = sorted(by_path.keys())
nA = len(next(iter(by_path.values()))[0])
Nstates = {p: len(by_path[p]) for p in paths}

# Mean-Q per path
M_meanQ = {p: np.mean(np.vstack(by_path[p]), axis=0) for p in paths}

# Action-frequency per path (argmax)
M_freq = {}
dominant = {}
for p in paths:
    best = [int(np.argmax(v)) for v in by_path[p]]
    c = Counter(best)
    dominant[p] = (c.most_common(1)[0][0], c.most_common(1)[0][1] / len(best), dict(c))
    freq = np.array([c.get(a, 0) for a in range(nA)], float)
    M_freq[p] = freq / (freq.sum() + 1e-12)

freq_mat = np.vstack([M_freq[p] for p in paths])        # (P, A)
meanq_mat = np.vstack([M_meanQ[p] for p in paths])      # (P, A)

# ---------- FIG 1: Action-frequency heatmap (policy fingerprint) ----------
plt.figure(figsize=(9, 4.2))
im = plt.imshow(freq_mat, aspect="auto")
plt.colorbar(im, label="P(argmax action)")
plt.yticks(range(len(paths)), [f"P{p} (n={Nstates[p]})" for p in paths])
plt.xticks(range(nA), [f"A{a}" for a in range(nA)])
plt.xlabel("Action")
plt.ylabel("Path")
plt.title("Motor policy fingerprint by path (action-frequency)")
plt.tight_layout()
f1 = os.path.join(OUTDIR, "action_frequency_heatmap.png")
plt.savefig(f1, dpi=200)
plt.close()

# ---------- FIG 2: Mean-Q per path (value landscape) ----------
# One plot per action so it’s readable without seaborn/subplots
for a in range(nA):
    plt.figure(figsize=(9, 3.5))
    xs = np.arange(len(paths))
    ys = meanq_mat[:, a]
    plt.bar(xs, ys)
    plt.xticks(xs, [f"P{p}" for p in paths])
    plt.ylabel("Mean Q")
    plt.xlabel("Path")
    plt.title(f"Mean Q by path for action A{a}")
    plt.tight_layout()
    fa = os.path.join(OUTDIR, f"meanQ_action_A{a}.png")
    plt.savefig(fa, dpi=200)
    plt.close()

# ---------- FIG 3: Pairwise motor cosine matrix (action-frequency) ----------
def cosine(a,b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    na = np.linalg.norm(a); nb = np.linalg.norm(b)
    if na == 0 or nb == 0: return np.nan
    return float(np.dot(a,b)/(na*nb))

P = len(paths)
C = np.zeros((P, P), float)
for i,p in enumerate(paths):
    for j,q in enumerate(paths):
        C[i,j] = cosine(M_freq[p], M_freq[q])

plt.figure(figsize=(6.5, 5.2))
im = plt.imshow(C, aspect="auto", vmin=np.nanmin(C), vmax=np.nanmax(C))
plt.colorbar(im, label="cosine(M_freq)")
plt.xticks(range(P), [f"P{p}" for p in paths], rotation=45, ha="right")
plt.yticks(range(P), [f"P{p}" for p in paths])
plt.title("Motor similarity across paths (action-frequency cosine)")
plt.tight_layout()
f3 = os.path.join(OUTDIR, "motor_similarity_matrix_actionfreq.png")
plt.savefig(f3, dpi=200)
plt.close()

# ---------- Text summary ----------
lines = []
lines.append("Paths found: " + ", ".join([f"P{p}" for p in paths]))
lines.append("States per path: " + str(Nstates))
lines.append("\nDominant action per path (argmax mode):")
for p in paths:
    a, frac, dist = dominant[p]
    lines.append(f"  P{p}: dominant A{a} in {100*frac:.1f}% states  dist={dist}")

# extremes in action-frequency cosine
best_pair = None; best_cos = -1
worst_pair = None; worst_cos = 2
for i,p in enumerate(paths):
    for q in paths[i+1:]:
        c = cosine(M_freq[p], M_freq[q])
        if np.isnan(c): continue
        if c > best_cos:
            best_cos = c; best_pair = (p,q)
        if c < worst_cos:
            worst_cos = c; worst_pair = (p,q)

lines.append("\nPairwise extremes (action-frequency motor cosine):")
lines.append(f"  Least similar pair: {worst_pair}  cos={worst_cos:.4f}")
lines.append(f"  Most similar pair : {best_pair}   cos={best_cos:.4f}")

txt = os.path.join(OUTDIR, "summary.txt")
with open(txt, "w") as f:
    f.write("\n".join(lines))

print("\nSaved figures to:", OUTDIR)
print(" - action_frequency_heatmap.png")
print(" - meanQ_action_A0..A{0}.png".format(nA-1))
print(" - motor_similarity_matrix_actionfreq.png")
print(" - summary.txt")
