import os, pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

QPATH = "saves/qtables/Qtable_global.pkl"
OUTDIR = "saves/figs_motor"
os.makedirs(OUTDIR, exist_ok=True)

P_A = 0
P_B = 11

# Action to arrow direction (x, y). (y positive is "up" in plot coordinates)
# If your action mapping differs, just edit these.
A2V = {
    0: (0, 1),   # UP
    1: (1, 0),   # RIGHT
    2: (0, -1),  # DOWN
    3: (-1, 0),  # LEFT
}

with open(QPATH, "rb") as f:
    Q = pickle.load(f)

# Collect actions per (y,x) for each path.
# Keys are like (path, y, x, ctx?) -> Qvec(4,)
acts_cell = {P_A: defaultdict(list), P_B: defaultdict(list)}
all_y, all_x = [], []

for k, v in Q.items():
    p = int(k[0])
    if p not in (P_A, P_B):
        continue

    state = tuple(k[1:])
    if len(state) < 2:
        continue

    y, x = int(state[0]), int(state[1])
    a = int(np.argmax(np.asarray(v, float)))

    acts_cell[p][(y, x)].append(a)
    all_y.append(y); all_x.append(x)

if not all_y:
    raise SystemExit("No states found for selected paths in Qtable_global.pkl")

H = max(all_y) + 1
W = max(all_x) + 1
print(f"Inferred grid size: H={H}, W={W}")

def dominant_action_map(p):
    """Return dict (y,x)->dominant action, and dict (y,x)->confidence (fraction)."""
    amap = {}
    conf = {}
    for cell, alist in acts_cell[p].items():
        c = Counter(alist)
        a, n = c.most_common(1)[0]
        amap[cell] = a
        conf[cell] = n / len(alist)
    return amap, conf

Amap, Aconf = dominant_action_map(P_A)
Bmap, Bconf = dominant_action_map(P_B)

# Disagreement cells: where BOTH have a dominant action and they differ
common_cells = set(Amap).intersection(Bmap)
diff_cells = [c for c in common_cells if Amap[c] != Bmap[c]]

print(f"Cells with actions for both paths: {len(common_cells)}")
print(f"Disagreement cells: {len(diff_cells)}")

def plot_actions(title, amap, conf, outfile):
    xs, ys, us, vs, cs = [], [], [], [], []
    for (y,x), a in amap.items():
        dx, dy = A2V.get(a, (0,0))
        xs.append(x); ys.append(y)
        us.append(dx); vs.append(dy)
        cs.append(conf.get((y,x), 1.0))

    xs = np.array(xs); ys = np.array(ys)
    us = np.array(us); vs = np.array(vs)

    plt.figure(figsize=(8, 5))
    plt.xlim(-0.5, W-0.5)
    plt.ylim(-0.5, H-0.5)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.gca().invert_yaxis()  # row 0 at top, like a grid map
    plt.grid(True)

    # quiver arrows (color encodes confidence by default colormap)
    plt.quiver(xs, ys, us, -vs, cs, angles='xy', scale_units='xy', scale=1)

    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()
    print("Saved:", outfile)

def plot_disagreement(outfile):
    # Plot both arrow fields on the same grid (two quivers),
    # and mark disagreement cells with X.
    plt.figure(figsize=(8, 5))
    plt.xlim(-0.5, W-0.5)
    plt.ylim(-0.5, H-0.5)
    plt.gca().set_aspect('equal', adjustable='box')
    plt.gca().invert_yaxis()
    plt.grid(True)

    # Path A arrows
    xs, ys, us, vs = [], [], [], []
    for (y,x), a in Amap.items():
        dx, dy = A2V.get(a, (0,0))
        xs.append(x); ys.append(y); us.append(dx); vs.append(dy)
    plt.quiver(np.array(xs), np.array(ys), np.array(us), -np.array(vs),
               angles='xy', scale_units='xy', scale=1, alpha=0.6)

    # Path B arrows
    xs, ys, us, vs = [], [], [], []
    for (y,x), a in Bmap.items():
        dx, dy = A2V.get(a, (0,0))
        xs.append(x); ys.append(y); us.append(dx); vs.append(dy)
    plt.quiver(np.array(xs), np.array(ys), np.array(us), -np.array(vs),
               angles='xy', scale_units='xy', scale=1, alpha=0.6)

    if diff_cells:
        dxs = [x for (y,x) in diff_cells]
        dys = [y for (y,x) in diff_cells]
        plt.scatter(dxs, dys, marker='x', s=60)

    plt.title(f"Disagreement map: P{P_A} vs P{P_B} (X = different dominant action)")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.tight_layout()
    plt.savefig(outfile, dpi=200)
    plt.close()
    print("Saved:", outfile)

plot_actions(f"P{P_A} dominant actions per cell", Amap, Aconf,
             os.path.join(OUTDIR, f"P{P_A}_actions.png"))
plot_actions(f"P{P_B} dominant actions per cell", Bmap, Bconf,
             os.path.join(OUTDIR, f"P{P_B}_actions.png"))
plot_disagreement(os.path.join(OUTDIR, f"P{P_A}_vs_P{P_B}_disagreement.png"))
