import pickle
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ---- LOAD Q TABLE ----
with open("saves/qtables/Qtable_global.pkl", "rb") as f:
    Q = pickle.load(f)

# ---- GROUP BY GOAL ----
by_goal = defaultdict(list)
for k,v in Q.items():
    gy,gx,y,x = k
    by_goal[(gy,gx)].append(np.asarray(v,float))

goals = sorted(by_goal.keys())
N = len(goals)

# ---- MOTOR UNIQUENESS (action frequency) ----
A = np.zeros((N,4))
for i,g in enumerate(goals):
    for qvec in by_goal[g]:
        a = int(np.argmax(qvec))
        A[i,a] += 1

def cos(u,v):
    nu=np.linalg.norm(u); nv=np.linalg.norm(v)
    return float(np.dot(u,v)/(nu*nv)) if nu>0 and nv>0 else np.nan

S_motor = np.zeros((N,N))
for i in range(N):
    for j in range(N):
        S_motor[i,j] = cos(A[i],A[j])

motor_uni = np.array([
    np.nanmean(1 - np.delete(S_motor[i], i))
    for i in range(N)
])

# ---- Q TABLE UNIQUENESS (value similarity) ----
Qmean = []
for g in goals:
    Qmean.append(np.mean(by_goal[g], axis=0))
Qmean = np.array(Qmean)

S_rep = np.zeros((N,N))
for i in range(N):
    for j in range(N):
        S_rep[i,j] = cos(Qmean[i], Qmean[j])

rep_uni = np.array([
    np.nanmean(1 - np.delete(S_rep[i], i))
    for i in range(N)
])

# ---- PRINT RESULTS ----
print("\nRep uniqueness vs Motor uniqueness:\n")
for i,g in enumerate(goals):
    print(f"Goal {g}  rep={rep_uni[i]:.4f}  motor={motor_uni[i]:.4f}")

# ---- SCATTER PLOT ----
plt.figure(figsize=(6,5))
plt.scatter(rep_uni, motor_uni)

for i in range(N):
    plt.text(rep_uni[i], motor_uni[i], str(goals[i]))

plt.xlabel("Rep uniqueness: mean(1-cos)")
plt.ylabel("Motor uniqueness: mean(1-cos)")
plt.title("Rep uniqueness vs Motor uniqueness")
plt.tight_layout()
plt.savefig("rep_vs_motor_uniqueness.png", dpi=200)
print("\nSaved plot: rep_vs_motor_uniqueness.png")
plt.show()
