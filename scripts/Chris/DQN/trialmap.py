# ------- SAFE DISPLAY + DEBUG FOR DANA MAP -------

import sys, os
import numpy as np

# 1) Try to force a GUI backend on macOS (before importing pyplot)
import matplotlib
if sys.platform == "darwin":
    try:
        matplotlib.use("TkAgg")   # needs Python with Tk support
    except Exception as e:
        print("Could not use TkAgg backend on macOS:", e)
# Fallback to non-interactive Agg is automatic; we'll still save PNGs.

import matplotlib.pyplot as plt

def quick_stats(name, arr):
    arr = np.asarray(arr)
    print(f"[{name}] dtype={arr.dtype}, shape={arr.shape}, "
          f"min={arr.min() if arr.size else 'NA'}, max={arr.max() if arr.size else 'NA'}")
    uniq = np.unique(arr) if arr.size else []
    print(f"[{name}] unique values (first 15): {uniq[:15]} (count={len(uniq)})")

def show_and_save(image, title, out_name, cmap="binary", origin="lower"):
    plt.figure(figsize=(8, 8))
    plt.imshow(image, cmap=cmap, interpolation="nearest", origin=origin)
    plt.title(title)
    plt.axis("off")
    # Try to show a window; regardless, also save to file
    try:
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)   # give the window a moment
    except Exception as e:
        print("Display error (likely headless):", e)
    os.makedirs("figs", exist_ok=True)
    out_path = os.path.join("figs", out_name)
    plt.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"Saved: {out_path}")
    plt.close()

def binarize(m):
    m = np.asarray(m)
    if m.dtype == bool:
        return m.copy()
    uniq = np.unique(m)
    if set(uniq.tolist()).issubset({0, 1}):
        return m.astype(bool)
    if set(uniq.tolist()).issubset({0, 255}):
        return (m >= 128)
    thr = np.median(m)
    return (m > thr)

# --- Expect these to exist from your code: original_map, env_data, rcv_x/y, target_x/y, etc. ---
try:
    quick_stats("original_map", original_map)
except NameError:
    print("original_map not in scope; skipping its preview.")

# Show the raw original map (helps catch bad thresholds)
try:
    show_and_save(original_map, "Original Map (raw)", "original_raw.png", cmap="gray")
except Exception as e:
    print("Could not display original map:", e)

# Show the resized (raw) map
try:
    quick_stats("resized_map", env_data["map"])
    show_and_save(env_data["map"], f"Resized Map (raw) {env_data['map'].shape[1]}x{env_data['map'].shape[0]}",
                  "resized_raw.png", cmap="gray")
except Exception as e:
    print("Could not display resized map (raw):", e)

# Show binarized (pure black/white) view
try:
    occ = binarize(env_data["map"])
    quick_stats("binarized(resized)", occ.astype(int))
    show_and_save(occ, "Resized Map (binarized, black=walls, white=free)",
                  "resized_binarized.png", cmap="binary")

    # Overlay RCV / Target on the binarized view
    plt.figure(figsize=(8, 8))
    plt.imshow(occ, cmap="binary", interpolation="nearest", origin="lower")
    ry, rx = env_data["rcv_location"]
    ty, tx = env_data["target_location"]
    plt.scatter([rx], [ry], marker="s", s=160, facecolors="none", edgecolors="black", linewidths=2, label="RCV")
    plt.scatter([tx], [ty], marker="o", s=180, facecolors="none", edgecolors="black", linewidths=2, label="Target")
    plt.legend(frameon=False, loc="upper right")
    plt.title("Resized Map with RCV/Target")
    plt.axis("off")
    try:
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.1)
    except Exception as e:
        print("Display error (likely headless):", e)
    os.makedirs("figs", exist_ok=True)
    path_overlay = os.path.join("figs", "resized_overlay.png")
    plt.savefig(path_overlay, bbox_inches="tight", dpi=150)
    print(f"Saved: {path_overlay}")
    plt.close()

except Exception as e:
    print("Could not display binarized map:", e)

print("\nIf no window appeared, open the saved images under ./figs/")
print("Tip (macOS): ensure your Python has Tk support. If needed:\n"
      "  brew install python-tk@3.10  (or matching your Python version)\n"
      "  python -c 'import matplotlib as m; print(m.get_backend())'")
