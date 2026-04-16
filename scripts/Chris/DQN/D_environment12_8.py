import pickle
import numpy as np
import matplotlib.pyplot as plt

# ----- ORIGINAL MAP (unchanged) -----
H, W = 600, 400
overhead_map = np.zeros((H, W), dtype=np.uint8)

# Roads
overhead_map[100:150, :] = 255
overhead_map[450:500, :] = 255
overhead_map[:, 100:150] = 255
overhead_map[:, 250:300] = 255

# Buildings
overhead_map[10:90, 10:90]   = 1
overhead_map[160:240, 10:90] = 2
overhead_map[260:440, 10:90] = 3
overhead_map[510:590, 10:90] = 4

overhead_map[10:90, 160:240]   = 5
overhead_map[160:240, 160:240] = 6
overhead_map[260:440, 160:240] = 7
overhead_map[510:590, 160:240] = 8

overhead_map[10:90, 310:390]   = 9
overhead_map[160:240, 310:390] = 10
overhead_map[260:440, 310:390] = 11
overhead_map[510:590, 310:390] = 12

# RCV and Target (row, col)
RCV_location    = (120, 20)
target_location = (470, 280)

# ----- SEMANTIC DOWNSCALE to 12x8 (rows, cols) -----
out_h, out_w = 12, 8

# Bin edges covering the whole map
row_edges = np.linspace(0, H, out_h + 1).astype(int)
col_edges = np.linspace(0, W, out_w + 1).astype(int)

small_map = np.zeros((out_h, out_w), dtype=np.uint8)

for i in range(out_h):
    r0, r1 = row_edges[i], row_edges[i + 1]
    for j in range(out_w):
        c0, c1 = col_edges[j], col_edges[j + 1]
        patch = overhead_map[r0:r1, c0:c1]

        # Priority 1: any road (255) -> road
        if np.any(patch == 255):
            small_map[i, j] = 255
            continue

        # Otherwise, most frequent building label (1..12); else 0
        labels = patch[(patch >= 1) & (patch <= 12)]
        if labels.size > 0:
            vals, counts = np.unique(labels, return_counts=True)
            small_map[i, j] = vals[np.argmax(counts)]
        else:
            small_map[i, j] = 0

# Map points to small grid bins
def map_point_to_small(r, c):
    i = np.searchsorted(row_edges, r, side='right') - 1
    j = np.searchsorted(col_edges, c, side='right') - 1
    i = max(0, min(out_h - 1, i))
    j = max(0, min(out_w - 1, j))
    return (i, j)

small_RCV    = map_point_to_small(*RCV_location)
small_target = map_point_to_small(*target_location)

# ----- SAVE SMALL MAP TO PICKLE -----
with open('dana_map_semantic_12x8v2.pkl', 'wb') as f:
    pickle.dump({
        "map": small_map,
        "rcv_location": small_RCV,
        "target_location": small_target
    }, f)

# ----- SHOW AND SAVE THE FIGURE -----
fig, axes = plt.subplots(1, 1, figsize=(6, 4))
axes.imshow(small_map, cmap='gray', interpolation='nearest')

# Plot RCV and Target
axes.plot(small_RCV[1], small_RCV[0], 'ro', label='RCV')
axes.plot(small_target[1], small_target[0], 'bx', label='Target')

# Title
axes.set_title(f"Semantic downscale ({out_h}×{out_w})")

# Add grid lines
axes.set_xticks(np.arange(-0.5, out_w, 1))
axes.set_yticks(np.arange(-0.5, out_h, 1))
axes.grid(color='black', linewidth=0.8)
axes.set_xticklabels([])  # Hide tick labels
axes.set_yticklabels([])

axes.legend()

# Save the figure as PNG
plt.savefig("dana_map_semantic_12x8v2.png", dpi=200, bbox_inches='tight')

plt.show()

