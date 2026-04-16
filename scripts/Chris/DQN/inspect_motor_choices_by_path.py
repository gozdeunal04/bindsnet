import pickle
import numpy as np
from collections import defaultdict, Counter

QPATH = "saves/qtables/Qtable_global.pkl"

# choose paths you want to inspect (edit freely)
PATHS_TO_CHECK = [0, 2, 11]   # <-- change as needed

ACTION_NAMES = {
    0: "UP",
    1: "RIGHT",
    2: "DOWN",
    3: "LEFT"
}

with open(QPATH, "rb") as f:
    Q = pickle.load(f)

# group by path
by_path = defaultdict(list)
by_state = defaultdict(dict)

for k, v in Q.items():
    p = int(k[0])
    state = tuple(k[1:])
    by_path[p].append(np.asarray(v, float))
    by_state[p][state] = int(np.argmax(v))

for p in PATHS_TO_CHECK:
    if p not in by_path:
        print(f"\nP{p} not found in Q-table")
        continue

    actions = [int(np.argmax(v)) for v in by_path[p]]
    c = Counter(actions)
    total = len(actions)

    print(f"\n=== PATH P{p} ===")
    print(f"States: {total}")
    for a,n in sorted(c.items()):
        print(f"  Action {a} ({ACTION_NAMES[a]}): {n} states ({100*n/total:.1f}%)")

    print("Raw distribution:", dict(c))

# --------- pairwise comparison (where actions differ) ---------
print("\n=== PAIRWISE ACTION DISAGREEMENT ===")

for i in range(len(PATHS_TO_CHECK)):
    for j in range(i+1, len(PATHS_TO_CHECK)):
        p, q = PATHS_TO_CHECK[i], PATHS_TO_CHECK[j]
        if p not in by_state or q not in by_state:
            continue

        common_states = set(by_state[p]).intersection(by_state[q])
        if not common_states:
            print(f"P{p} vs P{q}: no overlapping states")
            continue

        diff = sum(by_state[p][s] != by_state[q][s] for s in common_states)
        frac = diff / len(common_states)

        print(
            f"P{p} vs P{q}: "
            f"{diff}/{len(common_states)} states differ "
            f"({100*frac:.1f}%)"
        )
