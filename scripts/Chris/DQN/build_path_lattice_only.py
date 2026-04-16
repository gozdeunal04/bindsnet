#!/usr/bin/env python3
"""
build_path_lattice_only.py

Standalone builder that creates and saves the 5-D PATH lattice:
    (N_PATHS, H, W, T, C)  where C = EXC + INH + ASSOC

It does NOT train or evaluate. It just builds the cached lattice quickly and exits.

Assumptions (matching your main pipeline):
- strict (y,x) indexing
- WIDTH=8, HEIGHT=12 (Dana resized)
- uses the same local modules:
    Grid_Cells.GC_Population
    STDP_Q_Learning (not used here, imported only if needed elsewhere)
    D_environmentnew3_differentq (not used here)
    bindsnet nodes (for reservoir simulation)

Usage:
  python build_path_lattice_only.py \
      --out saves/res_spikes_PATH_lattice.pkl \
      --sim_time 1200 --exc 1200 --inh 1 --assoc 0

Optional:
  --params_json params.json   (loads overrides from a JSON file)
"""

from __future__ import annotations

import os, argparse, pickle as pkl
import numpy as np
import torch

# Headless matplotlib not required here.

# ---- BindsNET for the reservoir with context (+ optional associate) populations ----
from bindsnet.network import Network
from bindsnet.network.nodes import Input, AdaptiveLIFNodes
from bindsnet.network.topology import Connection
from bindsnet.network.monitors import Monitor

# ---- Local modules ----
from Grid_Cells import GC_Population


# ------------------ BindsNET reservoir with context (+ optional associate) populations ------------------
class ContextReservoir:
    """Small BindsNET network with GC + PATH-context (+ optional associate) populations."""
    def __init__(self,
                 N_in: int,
                 EXC_SIZE: int, INH_SIZE: int, ASSOC_SIZE: int,
                 CTX_SIZE: int,
                 w_in_exc: np.ndarray, w_in_inh: np.ndarray,
                 w_exc_exc: np.ndarray, w_exc_inh: np.ndarray,
                 w_inh_exc: np.ndarray, w_inh_inh: np.ndarray,
                 w_ctx_exc: np.ndarray, w_ctx_inh: np.ndarray,
                 w_exc_assoc: np.ndarray | None = None, w_inh_assoc: np.ndarray | None = None,
                 hyper_params: dict | None = None):
        self.N_in = int(N_in)
        self.EXC = int(EXC_SIZE)
        self.INH = int(INH_SIZE)
        self.ASSOC = int(ASSOC_SIZE)
        self.CTX = int(CTX_SIZE)
        self.hp = dict(hyper_params or {})

        # Nodes
        self.net = Network(dt=1.0)
        self.inp_gc = Input(n=self.N_in)
        self.inp_ctx = Input(n=self.CTX)  # PATH-context population (one neuron per path)
        self.exc = AdaptiveLIFNodes(
            n=self.EXC,
            refrac=self.hp.get("exc_refrac", 1),
            reset=self.hp.get("exc_reset", -64),
            thresh=self.hp.get("exc_thresh", -49),
            tc_decay=self.hp.get("exc_tc_decay", 20),
            tc_theta_decay=self.hp.get("exc_tc_theta_decay", 10_000),
            theta_plus=self.hp.get("exc_theta_plus", 0),
        )
        self.inh = AdaptiveLIFNodes(
            n=self.INH,
            refrac=self.hp.get("inh_refrac", 1),
            reset=self.hp.get("inh_reset", -64),
            thresh=self.hp.get("inh_thresh", -60),
            tc_decay=self.hp.get("inh_tc_decay", 10_000),
            tc_theta_decay=self.hp.get("inh_tc_theta_decay", 10_000),
            theta_plus=self.hp.get("inh_theta_plus", 0),
        )

        # Optional associate population (receives from exc/inh)
        self.assoc = None
        if self.ASSOC > 0:
            self.assoc = AdaptiveLIFNodes(
                n=self.ASSOC,
                refrac=self.hp.get("assoc_refrac", self.hp.get("exc_refrac", 1)),
                reset=self.hp.get("assoc_reset", self.hp.get("exc_reset", -64)),
                thresh=self.hp.get("assoc_thresh", self.hp.get("exc_thresh", -49)),
                tc_decay=self.hp.get("assoc_tc_decay", self.hp.get("exc_tc_decay", 20)),
                tc_theta_decay=self.hp.get("assoc_tc_theta_decay",
                                            self.hp.get("exc_tc_theta_decay", 10_000)),
                theta_plus=self.hp.get("assoc_theta_plus", self.hp.get("exc_theta_plus", 0)),
            )

        # Register layers
        self.net.add_layer(self.inp_gc, name="inp_gc")
        self.net.add_layer(self.inp_ctx, name="inp_ctx")
        self.net.add_layer(self.exc, name="exc")
        self.net.add_layer(self.inh, name="inh")
        if self.assoc is not None:
            self.net.add_layer(self.assoc, name="assoc")

        def _conn(src, dst, w):
            wT = torch.tensor(w, dtype=torch.float32)
            return Connection(source=src, target=dst, w=wT)

        # GC → exc/inh
        self.c_in_exc = _conn(self.inp_gc, self.exc, w_in_exc)
        self.c_in_inh = _conn(self.inp_gc, self.inh, w_in_inh)
        # PATH-context → exc/inh
        self.c_ctx_exc = _conn(self.inp_ctx, self.exc, w_ctx_exc)
        self.c_ctx_inh = _conn(self.inp_ctx, self.inh, w_ctx_inh)
        # recurrent exc/inh
        self.c_exc_exc = _conn(self.exc, self.exc, w_exc_exc)
        self.c_exc_inh = _conn(self.exc, self.inh, w_exc_inh)
        self.c_inh_exc = _conn(self.inh, self.exc, w_inh_exc)
        self.c_inh_inh = _conn(self.inh, self.inh, w_inh_inh)

        if self.assoc is not None:
            if w_exc_assoc is not None:
                self.c_exc_assoc = _conn(self.exc, self.assoc, w_exc_assoc)
                self.net.add_connection(self.c_exc_assoc, source="exc", target="assoc")
            if w_inh_assoc is not None:
                self.c_inh_assoc = _conn(self.inh, self.assoc, w_inh_assoc)
                self.net.add_connection(self.c_inh_assoc, source="inh", target="assoc")

        # Add connections
        self.net.add_connection(self.c_in_exc, source="inp_gc", target="exc")
        self.net.add_connection(self.c_in_inh, source="inp_gc", target="inh")
        self.net.add_connection(self.c_ctx_exc, source="inp_ctx", target="exc")
        self.net.add_connection(self.c_ctx_inh, source="inp_ctx", target="inh")
        self.net.add_connection(self.c_exc_exc, source="exc", target="exc")
        self.net.add_connection(self.c_exc_inh, source="exc", target="inh")
        self.net.add_connection(self.c_inh_exc, source="inh", target="exc")
        self.net.add_connection(self.c_inh_inh, source="inh", target="inh")

        # Monitors
        self.m_exc = Monitor(self.exc, state_vars=("s",), time=None)
        self.m_inh = Monitor(self.inh, state_vars=("s",), time=None)
        self.net.add_monitor(self.m_exc, name="m_exc")
        self.net.add_monitor(self.m_inh, name="m_inh")
        if self.assoc is not None:
            self.m_assoc = Monitor(self.assoc, state_vars=("s",), time=None)
            self.net.add_monitor(self.m_assoc, name="m_assoc")
        else:
            self.m_assoc = None

    def get_spikes(self, gc_spikes_TxN: np.ndarray, ctx_spikes_TxK: np.ndarray, sim_time: int):
        T = int(sim_time)
        if gc_spikes_TxN.shape[0] != T:
            raise ValueError(f"gc spikes T mismatch: got {gc_spikes_TxN.shape[0]} expected {T}")
        if ctx_spikes_TxK.shape[0] != T:
            raise ValueError(f"ctx spikes T mismatch: got {ctx_spikes_TxK.shape[0]} expected {T}")
        if gc_spikes_TxN.shape[1] != self.N_in:
            raise ValueError("gc spikes N mismatch")
        if ctx_spikes_TxK.shape[1] != self.CTX:
            raise ValueError("ctx spikes CTX mismatch")

        self.net.reset_state_variables()
        self.m_exc.reset_state_variables()
        self.m_inh.reset_state_variables()
        if self.m_assoc is not None:
            self.m_assoc.reset_state_variables()

        in_gc = torch.as_tensor(gc_spikes_TxN, dtype=torch.float32)
        in_ctx = torch.as_tensor(ctx_spikes_TxK, dtype=torch.float32)
        inputs = {"inp_gc": in_gc, "inp_ctx": in_ctx}
        self.net.run(inputs=inputs, time=T, input_time_dim=0, one_step=False)

        s_exc = self.m_exc.get("s").to(torch.float32)
        s_inh = self.m_inh.get("s").to(torch.float32)
        if self.assoc is not None and self.m_assoc is not None:
            s_assoc = self.m_assoc.get("s").to(torch.float32)
        else:
            s_assoc = torch.zeros(T, 0, dtype=torch.float32)

        # squeeze batch dim if present
        if s_exc.ndim == 3 and s_exc.size(1) == 1: s_exc = s_exc.squeeze(1)
        if s_inh.ndim == 3 and s_inh.size(1) == 1: s_inh = s_inh.squeeze(1)
        if s_assoc.ndim == 3 and s_assoc.size(1) == 1: s_assoc = s_assoc.squeeze(1)

        return s_exc, s_inh, s_assoc


def build_path_ids(tasks, eval_tasks):
    all_pairs = []
    for pair in tasks:
        if pair not in all_pairs:
            all_pairs.append(pair)
    for pair in eval_tasks:
        if pair not in all_pairs:
            all_pairs.append(pair)

    PATH_LIST = []
    PATH2ID = {}
    for (start_xy, goal_xy) in all_pairs:
        key = (tuple(start_xy), tuple(goal_xy))
        if key not in PATH2ID:
            pid = len(PATH_LIST)
            PATH2ID[key] = pid
            PATH_LIST.append(key)
    return PATH_LIST, PATH2ID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="saves/res_spikes_PATH_lattice.pkl")
    ap.add_argument("--meta_out", default="saves/path_context_meta.pkl")
    ap.add_argument("--sim_time", type=int, default=1200)
    ap.add_argument("--exc", type=int, default=1200)
    ap.add_argument("--inh", type=int, default=1)
    ap.add_argument("--assoc", type=int, default=0)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--height", type=int, default=12)
    ap.add_argument("--ctx_step", type=int, default=20, help="context spike period (ms)")
    ap.add_argument("--params_json", default=None, help="Optional JSON with overrides")
    args = ap.parse_args()

    # Defaults matching your main script
    primes = np.array([3,5,7,11,13,17,19,23,29,31,37,41,43,47,53])
    params = {
        "num_modules": 5,
        "offsets_per_module": 3,
        "scales": primes,
        "global_scale": 0.25,
        "rotations": [0, np.pi/3, (np.pi/3)*2, np.pi],
        "sharpness": 1.25,
        "hyperparams": {
            "exc_refrac": 1, "exc_reset": -64, "exc_tc_decay": 20,
            "exc_tc_theta_decay": 10_000, "exc_theta_plus": 0, "exc_thresh": -49,
            "inh_refrac": 1, "inh_reset": -64, "inh_tc_decay": 10_000,
            "inh_tc_theta_decay": 10_000, "inh_theta_plus": 0, "inh_thresh": -60,
        },
        "ranges": {
            "in_exc": (0, 6.5),
            "in_inh": (0, 1),
            "exc_exc": (0, 1),
            "exc_inh": (0, 1),
            "inh_exc": (-1, 0),
            "inh_inh": (-1, 0),
        },
        "sparsities": {
            "in_exc": 0.12,
            "in_inh": 0.0,
            "exc_exc": 0.0,
            "exc_inh": 0.0,
            "inh_exc": 0.0,
            "inh_inh": 0.0,
            # optional ctx sparsities
            "ctx_exc": 0.05,
            "ctx_inh": 0.0,
        },
        "tasks": [((2,0),(0,2)), ((2,0),(2,3))],
        "eval_tasks": [],
    }

    if args.params_json is not None:
        import json
        with open(args.params_json, "r") as f:
            overrides = json.load(f)
        # shallow merge (good enough for typical overrides)
        for k,v in overrides.items():
            params[k] = v

    WIDTH, HEIGHT = int(args.width), int(args.height)
    SIM_TIME = int(args.sim_time)
    EXC_SIZE, INH_SIZE, ASSOC_SIZE = int(args.exc), int(args.inh), int(args.assoc)

    tasks = params.get("tasks", [])
    eval_tasks = params.get("eval_tasks", [])
    PATH_LIST, PATH2ID = build_path_ids(tasks, eval_tasks)
    N_PATHS = len(PATH_LIST)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.meta_out) or ".", exist_ok=True)

    print(f"[BUILD] WIDTH={WIDTH} HEIGHT={HEIGHT} T={SIM_TIME} EXC={EXC_SIZE} INH={INH_SIZE} ASSOC={ASSOC_SIZE}")
    print(f"[PATHS] N_PATHS={N_PATHS}")

    # Build GC activity/spikes
    gc_pop = GC_Population(
        params["num_modules"], params["offsets_per_module"], params["global_scale"],
        params["scales"], params["rotations"], params["sharpness"]
    )

    gc_activity = np.zeros((HEIGHT, WIDTH, gc_pop.n_cells), dtype=np.float32)
    for y in range(HEIGHT):
        for x in range(WIDTH):
            gc_activity[y, x] = gc_pop.activity((x, y))

    def spike_train_generator(gc_act: np.ndarray, sim_time: int, max_firing_rates):
        time_denominator = 1000
        H, W, N = gc_act.shape
        spike_trains = np.zeros((H, W, sim_time, N), dtype=np.float32)
        for y in range(H):
            for x in range(W):
                for k in range(N):
                    activity = gc_act[y, x, k]
                    max_freq = max_firing_rates[k]
                    spike_rate = activity * max_freq / time_denominator
                    if spike_rate > 0:
                        step = max(1, int(1.0 / float(spike_rate)))
                        spike_trains[y, x, ::step, k] = 1.0
        return spike_trains

    gc_spikes_yx_tk = spike_train_generator(
        gc_activity, sim_time=SIM_TIME, max_firing_rates=gc_pop.max_firing_rates
    )

    def gen(in_size, out_size, sparsity, w_range, negate=False):
        _wmin, wmax = w_range
        w = np.zeros(in_size * out_size, dtype=np.float32)
        n = int(max(0.0, sparsity) * in_size * out_size)
        if n > 0:
            w[:n] = 1.0
            np.random.shuffle(w)
            w *= float(wmax)
        w = w.reshape(in_size, out_size).astype(np.float32)
        return (-w if negate else w)

    RANGES = params["ranges"]
    SPARSITIES = params["sparsities"]

    N_in = gc_pop.n_cells
    w_in_exc = gen(N_in, EXC_SIZE, SPARSITIES["in_exc"], RANGES["in_exc"])
    w_in_inh = gen(N_in, INH_SIZE, SPARSITIES["in_inh"], RANGES["in_inh"])

    # PATH-context → exc/inh
    w_ctx_exc = gen(N_PATHS, EXC_SIZE,
                    min(1.0, max(0.02, float(SPARSITIES.get("ctx_exc", 0.05)))),
                    (0, max(0.5, RANGES["in_exc"][1]*0.5)))
    w_ctx_inh = gen(N_PATHS, INH_SIZE,
                    min(1.0, max(0.0, float(SPARSITIES.get("ctx_inh", 0.0)))),
                    (0, max(0.2, RANGES["in_inh"][1]*0.5)))

    w_exc_exc = gen(EXC_SIZE, EXC_SIZE, SPARSITIES["exc_exc"], RANGES["exc_exc"])
    w_exc_inh = gen(EXC_SIZE, INH_SIZE, SPARSITIES["exc_inh"], RANGES["exc_inh"])
    w_inh_exc = gen(INH_SIZE, EXC_SIZE, SPARSITIES["inh_exc"], RANGES["inh_exc"], negate=True)
    w_inh_inh = gen(INH_SIZE, INH_SIZE, SPARSITIES["inh_inh"], RANGES["inh_inh"], negate=True)

    # Optional assoc
    w_exc_assoc = w_inh_assoc = None
    if ASSOC_SIZE > 0:
        w_exc_assoc = gen(EXC_SIZE, ASSOC_SIZE, float(SPARSITIES.get("exc_assoc", 0.05)), RANGES["exc_exc"])
        w_inh_assoc = gen(INH_SIZE, ASSOC_SIZE, float(SPARSITIES.get("inh_assoc", 0.0)), RANGES["inh_inh"], negate=True)

    reservoir = ContextReservoir(
        N_in=N_in, EXC_SIZE=EXC_SIZE, INH_SIZE=INH_SIZE, ASSOC_SIZE=ASSOC_SIZE,
        CTX_SIZE=N_PATHS,
        w_in_exc=w_in_exc, w_in_inh=w_in_inh,
        w_exc_exc=w_exc_exc, w_exc_inh=w_exc_inh,
        w_inh_exc=w_inh_exc, w_inh_inh=w_inh_inh,
        w_ctx_exc=w_ctx_exc, w_ctx_inh=w_ctx_inh,
        w_exc_assoc=w_exc_assoc, w_inh_assoc=w_inh_assoc,
        hyper_params=params.get("hyperparams", {}),
    )

    C_res = EXC_SIZE + INH_SIZE + ASSOC_SIZE
    res_spikes_p_yx_t_c = torch.zeros(N_PATHS, HEIGHT, WIDTH, SIM_TIME, C_res, dtype=torch.float32)

    base_ctx = np.zeros((SIM_TIME, N_PATHS), dtype=np.float32)
    def ctx_pattern_for(P: int):
        ctx = base_ctx.copy()
        step = max(1, int(args.ctx_step))
        ctx[::step, P] = 1.0
        return ctx

    for P in range(N_PATHS):
        print(f"[BUILD] PATH {P+1}/{N_PATHS}")
        ctx_TxK = ctx_pattern_for(P)
        for y in range(HEIGHT):
            for x in range(WIDTH):
                gc_TxN = gc_spikes_yx_tk[y, x]
                exc_TxE, inh_TxI, assoc_TxA = reservoir.get_spikes(gc_TxN, ctx_TxK, sim_time=SIM_TIME)
                res_spikes_p_yx_t_c[P, y, x] = torch.cat((exc_TxE, inh_TxI, assoc_TxA), dim=-1)

    # Save lattice + meta
    with open(args.out, "wb") as f:
        pkl.dump(res_spikes_p_yx_t_c, f)
    with open(args.meta_out, "wb") as f:
        pkl.dump({"PATH_LIST": PATH_LIST, "PATH2ID": PATH2ID}, f)

    print(f"[DONE] Saved 5-D lattice: {args.out}")
    print(f"[DONE] Saved meta: {args.meta_out}")
    print(f"[SHAPE] {tuple(res_spikes_p_yx_t_c.shape)}  (N_PATHS,H,W,T,C)")

if __name__ == "__main__":
    main()
