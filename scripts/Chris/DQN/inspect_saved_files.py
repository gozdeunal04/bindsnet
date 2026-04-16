import pickle
import numpy as np

FILES = [
    "saves",
    "saves/Q_by_path.pkl",
    "saves/path_representations.pkl",
    "saves/qtables/Qtable_global.pkl",
]

def inspect(obj, name=""):
    print(f"\n--- {name} ---")
    print("Type:", type(obj))

    if isinstance(obj, dict):
        print("Keys (first 10):", list(obj.keys())[:10])
        k = next(iter(obj))
        print("Sample key:", k)
        v = obj[k]
        print("Value type:", type(v))
        try:
            print("Value shape:", np.asarray(v).shape)
        except:
            pass

    elif isinstance(obj, np.ndarray):
        print("Shape:", obj.shape)

for f in FILES:
    try:
        if f.endswith(".pkl"):
            with open(f, "rb") as fh:
                obj = pickle.load(fh)
            inspect(obj, f)
        else:
            print(f"\n--- {f} exists? ---")
            print("YES")
    except Exception as e:
        print(f"\n--- {f} ---")
        print("ERROR:", e)
