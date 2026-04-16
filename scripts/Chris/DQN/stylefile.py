import argparse
import pickle as pkl
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

parser = argparse.ArgumentParser()
parser.add_argument("--data", required=True, help="Path to overlay_raster_data.pkl")
parser.add_argument("--out", default=None, help="Output png path")
parser.add_argument("--size", type=float, default=8.0, help="Marker size")
parser.add_argument("--alpha", type=float, default=0.7, help="Marker alpha")
parser.add_argument("--marker", type=str, default="s", help="Marker style, e.g. s, o, .")
parser.add_argument("--width", type=float, default=14.0)
parser.add_argument("--height", type=float, default=6.0)
parser.add_argument("--dpi", type=int, default=300)
args = parser.parse_args()

with open(args.data, "rb") as f:
    D = pkl.load(f)

cell_yx = tuple(D["cell_yx"])
K = int(D["K"])
P = int(D["P"])
series = D["series"]
path_list = D["path_list"]

colors = plt.cm.tab20(np.linspace(0, 1, max(P, 3)))

plt.figure(figsize=(args.width, args.height))

for entry in series:
    pid = entry["pid"]
    t_idx = entry["t_idx"]
    n_idx = entry["n_idx"]
    if len(t_idx) == 0:
        continue
    plt.scatter(
        t_idx,
        n_idx,
        s=args.size,
        marker=args.marker,
        color=colors[pid],
        alpha=args.alpha,
        label=f"P{pid}: {path_list[pid][0]}→{path_list[pid][1]}" if pid < len(path_list) else f"P{pid}"
    )

plt.gca().invert_yaxis()
plt.xlabel("Time (ms)")
plt.ylabel("Selected neuron (0..K-1)")
plt.title(f"Overlay raster (ALL paths) @ cell(y,x)=({cell_yx[0]},{cell_yx[1]}) | K={K} | P={P}")
plt.legend(loc="upper right", fontsize=6, framealpha=0.6, ncol=1)
plt.tight_layout()

out = args.out
if out is None:
    out = os.path.join(os.path.dirname(args.data), "overlay_raster_redrawn.png")

plt.savefig(out, dpi=args.dpi)
print("saved:", out)