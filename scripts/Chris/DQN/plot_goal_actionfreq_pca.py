import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Load Q-table
with open("saves/qtables/Qtable_global.pkl", "rb") as f:
    Q = pickle.load(f)

# Collect unique goals
goals = sorted({(k[0],k[1]) for k in Q.keys()})
Gidx = {g:i for i,g in enumerate(goals)}

A = np.zeros((len(goals), 4))

# Build action-frequency vectors per goal
for k,v in Q.items():
    gy,gx,y,x = k
    a = int(np.argmax(v))
    A[Gidx[(gy,gx)], a] += 1

# PCA
pca = PCA(n_components=2)
proj = pca.fit_transform(A)

plt.figure(figsize=(6,6))
for i,g in enumerate(goals):
    plt.scatter(proj[i,0], proj[i,1])
    plt.text(proj[i,0], proj[i,1], str(g))

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("Goal representations in action space")
plt.tight_layout()
plt.savefig("goal_actionfreq_pca.png", dpi=300)
print("Saved goal_actionfreq_pca.png")
