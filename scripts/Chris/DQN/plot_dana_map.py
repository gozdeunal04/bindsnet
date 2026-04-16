import pickle
import numpy as np
import matplotlib.pyplot as plt

# Load the environment map from dana_map.pkl
with open("dana_map.pkl", "rb") as f:
    data = pickle.load(f)

map_data = data["map"]
rcv_location = data.get("rcv_location", (0, 0))
target_location = data.get("target_location", (0, 0))

# Print map info
print(f"Map shape: {map_data.shape}")
print(f"RCV (agent start) location: {rcv_location}")
print(f"Target location: {target_location}")

# Create plot
fig, ax = plt.subplots(figsize=(8, 8))
ax.set_title("Dana Map Overview")

# Binary mask for traversable and non-traversable
# Assume 255 = traversable, everything else = obstacle
traversable_mask = map_data == 255
non_traversable_mask = ~traversable_mask

# Plot traversable areas (white)
ax.imshow(traversable_mask, cmap='gray', interpolation='none')

# Mark RCV and Target
ry, rx = rcv_location
ty, tx = target_location

ax.plot(rx, ry, 'go', markersize=10, label='Agent Start (RCV)')
ax.plot(tx, ty, 'ro', markersize=10, label='Target')

# Add legend and labels
ax.legend(loc='upper right')
ax.set_xlabel("X-axis (columns)")
ax.set_ylabel("Y-axis (rows)")
ax.set_xticks([])
ax.set_yticks([])

plt.tight_layout()
plt.show()
