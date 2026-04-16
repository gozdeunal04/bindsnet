# maze_white_bg_high_contrast.py
# White background, black maze lines, tick circles kept. No red dots, no Q-values.
# Axes: x = column (pickle) 0..7 → right, y = row (pickle) 0..11 → downward.

import pickle as pkl
import numpy as np
import matplotlib.pyplot as plt

MAP_PKL = "dana_map_semantic_12x8.pkl"  # keys: map, rcv_location, target_location

def load_map(path=MAP_PKL):
    with open(path, "rb") as f:
        d = pkl.load(f)
    m = np.asarray(d["map"], dtype=np.uint8)  # (rows=12, cols=8)
    assert m.shape == (12, 8), f"Expected (12,8), got {m.shape}"
    start_r, start_c = map(int, d["rcv_location"])
    end_r,   end_c   = map(int, d["target_location"])
    return m, (start_r, start_c), (end_r, end_c)

def draw_maze_high_contrast(
    m, start_rc, end_rc,
    *,
    wall_color="black",
    wall_lw=2.0,
    tick_circle_size=28,
    outfile="maze_white_bg_high_contrast.png",
    dpi=300
):
    # Pure white background, black walls only
    H, W = m.shape  # H=12 rows (y), W=8 cols (x)
    free = (m == 255).astype(np.uint8)  # roads

    fig, ax = plt.subplots(figsize=(4.8, 6.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    # No imshow overlay: keep the background pure white
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)  # y downward
    ax.set_aspect("equal", adjustable="box")

    # Draw maze walls as crisp black segments where free changes (no antialiasing)
    # Vertical boundaries between col j and j+1 at x = j+0.5
    for j in range(W - 1):
        x = j + 0.5
        for i in range(H):
            if free[i, j] != free[i, j + 1]:
                ax.plot([x, x], [i - 0.5, i + 0.5],
                        color=wall_color, linewidth=wall_lw,
                        solid_capstyle="butt", antialiased=False, zorder=2)

    # Horizontal boundaries between row i and i+1 at y = i+0.5
    for i in range(H - 1):
        y = i + 0.5
        for j in range(W):
            if free[i, j] != free[i + 1, j]:
                ax.plot([j - 0.5, j + 0.5], [y, y],
                        color=wall_color, linewidth=wall_lw,
                        solid_capstyle="butt", antialiased=False, zorder=2)

    # Outer border
    ax.plot([-0.5, W - 0.5], [-0.5, -0.5], color=wall_color, linewidth=wall_lw,
            solid_capstyle="butt", antialiased=False, zorder=2)
    ax.plot([-0.5, W - 0.5], [H - 0.5, H - 0.5], color=wall_color, linewidth=wall_lw,
            solid_capstyle="butt", antialiased=False, zorder=2)
    ax.plot([-0.5, -0.5], [-0.5, H - 0.5], color=wall_color, linewidth=wall_lw,
            solid_capstyle="butt", antialiased=False, zorder=2)
    ax.plot([W - 0.5, W - 0.5], [-0.5, H - 0.5], color=wall_color, linewidth=wall_lw,
            solid_capstyle="butt", antialiased=False, zorder=2)

    # Start / End markers (no other dots)
    sr, sc = start_rc
    er, ec = end_rc
    ax.plot(sc, sr, "bo", markersize=7, zorder=3)  # START = blue
    ax.plot(ec, er, "go", markersize=7, zorder=3)  # END   = green

    # Major ticks (numbers only)
    ax.set_xticks(range(W))
    ax.set_yticks(range(H))
    ax.tick_params(axis="both", which="both", length=0, width=0)  # no tick marks
    ax.minorticks_off()

    # Keep only left/bottom spines for a clean look
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel("x = column (pickle)")
    ax.set_ylabel("y = row (pickle) [downward]")

    # Tick circles (bottom & left), crisp black on white
    xs = np.arange(W)
    ys = np.full_like(xs, -0.5, dtype=float)
    ax.scatter(xs, ys, s=tick_circle_size, facecolors="white", edgecolors="black", zorder=4)
    ys2 = np.arange(H)
    xs2 = np.full_like(ys2, -0.5, dtype=float)
    ax.scatter(xs2, ys2, s=tick_circle_size, facecolors="white", edgecolors="black", zorder=4)

    plt.savefig(outfile, dpi=dpi, bbox_inches="tight", transparent=False)
    plt.close()
    return outfile

if __name__ == "__main__":
    m, start_rc, end_rc = load_map(MAP_PKL)
    out = draw_maze_high_contrast(m, start_rc, end_rc)
    print(f"Saved: {out}")

