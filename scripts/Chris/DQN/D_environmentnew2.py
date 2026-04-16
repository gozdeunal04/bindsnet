# maze_env_pkl_axes_q4.py
# Axes match the PICKLE coordinate space in *Quadrant IV style*:
#   - Origin at TOP-LEFT
#   - x-axis = column increases to the RIGHT (0..7)
#   - y-axis = row    increases DOWN      (0..11)
# Internally we still transpose (Option B) to build connectivity, but all
# inputs/outputs/plots use PICKLE coordinates (row, col).
#
# Colors: path=red, agent/start=blue, target=green.

import pickle as pkl
from collections import deque
from enum import Enum
import numpy as np
import matplotlib.pyplot as plt

MAP_PKL = "dana_map_semantic_12x8.pkl"  # pickle must be shape (rows=12, cols=8)


# ---------------- Minimal stand-ins (mirror labyrinth.* behavior) ----------------

class Direction(Enum):
    N = 0
    E = 1
    S = 2
    W = 3

class Cell:
    __slots__ = ("coordinates", "open_walls")
    def __init__(self, row: int, col: int):
        # Store coordinates as (row, col) in PICKLE space (NOT x,y)
        self.coordinates = (int(row), int(col))
        self.open_walls = set()
    def __eq__(self, other): return isinstance(other, Cell) and self.coordinates == other.coordinates
    def __hash__(self): return hash(self.coordinates)
    def __repr__(self): return f"Cell(row={self.coordinates[0]}, col={self.coordinates[1]})"


class Maze:
    """
    Build a grid-graph from pickle (12x8), but TRANSPOSE to (8x12) internally for the graph.
    Pickle:
      - data["map"]             -> uint8 array shape (12 rows, 8 cols)
      - data["rcv_location"]    -> (row, col)  start
      - data["target_location"] -> (row, col)  goal
    Traversable values: 0 (background) and 255 (road). Buildings 1..12 are walls.

    IMPORTANT: cell.coordinates are ALWAYS (row, col) in PICKLE space.
    """
    def __init__(self, map_pkl: str = MAP_PKL, traversable_values=(0, 255)):
        with open(map_pkl, "rb") as f:
            data = pkl.load(f)

        grid_pkl = np.array(data["map"], dtype=np.uint8)   # (rows=12, cols=8)
        rows_pkl, cols_pkl = grid_pkl.shape
        assert (rows_pkl, cols_pkl) == (12, 8), f"Expected (12,8) pickle grid; got {grid_pkl.shape}"

        # Expose pickle-space sizes for plotting
        self.pkl_rows = rows_pkl  # 12
        self.pkl_cols = cols_pkl  # 8

        # Transpose for internal graph grid: now (rows=8, cols=12) in ENV space
        grid_env = grid_pkl.T
        H_env, W_env = grid_env.shape  # H_env=8 rows, W_env=12 cols

        # Save both forms
        self._grid_env = grid_env       # used for connectivity
        self._grid_pkl = grid_pkl       # used for plotting with pickle axes (Quadrant IV)
        self._trav = set(int(v) for v in traversable_values)

        # ENV sizes (not used for plotting)
        self.width  = W_env   # 12
        self.height = H_env   # 8

        # Start/goal from pickle (row, col); keep cells in PICKLE space
        s_row, s_col = map(int, data["rcv_location"])
        g_row, g_col = map(int, data["target_location"])
        self.start_cell = Cell(s_row, s_col)
        self.end_cell   = Cell(g_row, g_col)

        # Build cells indexed by ENV indices, but store (row,col) in PICKLE space
        # Mapping between spaces due to transpose:
        #   pickle (row, col)  <->  env (row_env=col, col_env=row)
        self._cells_env = [[None for _ in range(H_env)] for _ in range(W_env)]  # [col_env][row_env]
        for row_env in range(H_env):     # 0..7
            for col_env in range(W_env): # 0..11
                row_pkl = col_env            # swap
                col_pkl = row_env
                self._cells_env[col_env][row_env] = Cell(row_pkl, col_pkl)

        def env_inb(r, c): return 0 <= r < H_env and 0 <= c < W_env

        # Open walls per ENV grid (4-neighborhood) using traversable in ENV grid
        for row_env in range(H_env):
            for col_env in range(W_env):
                if self._grid_env[row_env, col_env] not in self._trav:
                    continue
                cell = self._cells_env[col_env][row_env]
                if env_inb(row_env-1, col_env) and self._grid_env[row_env-1, col_env] in self._trav:
                    cell.open_walls.add(Direction.N)
                if env_inb(row_env, col_env+1) and self._grid_env[row_env, col_env+1] in self._trav:
                    cell.open_walls.add(Direction.E)
                if env_inb(row_env+1, col_env) and self._grid_env[row_env+1, col_env] in self._trav:
                    cell.open_walls.add(Direction.S)
                if env_inb(row_env, col_env-1) and self._grid_env[row_env, col_env-1] in self._trav:
                    cell.open_walls.add(Direction.W)

        # If start/goal are on buildings, bridge to adjacent traversable (in ENV space)
        def bridge_anchor(cell: Cell):
            r_env, c_env = cell.coordinates[1], cell.coordinates[0]  # pickle->env
            if env_inb(r_env, c_env) and self._grid_env[r_env, c_env] in self._trav and self._cells_env[c_env][r_env].open_walls:
                return
            rev = {Direction.N: Direction.S, Direction.S: Direction.N,
                   Direction.E: Direction.W, Direction.W: Direction.E}
            for d, (dr, dc) in {Direction.N:(-1,0), Direction.E:(0,1),
                                Direction.S:(1,0),  Direction.W:(0,-1)}.items():
                nr, nc = r_env + dr, c_env + dc
                if env_inb(nr, nc) and self._grid_env[nr, nc] in self._trav:
                    self._cells_env[c_env][r_env].open_walls.add(d)
                    self._cells_env[nc][nr].open_walls.add(rev[d])

        bridge_anchor(self.start_cell)
        bridge_anchor(self.end_cell)

        # Compute shortest path in ENV space but store as Cells with PICKLE coords
        self.path = self._bfs_path_pickle_cells(self.start_cell, self.end_cell)

    # Access by pickle (row, col): returns Cell(row,col)
    def __getitem__(self, key):
        row_pkl, col_pkl = key
        row_env, col_env = col_pkl, row_pkl  # pickle->env
        return self._cells_env[col_env][row_env]

    def _neighbors_env(self, row_env, col_env):
        for d, (dr, dc) in {Direction.N:(-1,0), Direction.E:(0,1),
                            Direction.S:(1,0),  Direction.W:(0,-1)}.items():
            nr, nc = row_env + dr, col_env + dc
            if 0 <= nr < self.height and 0 <= nc < self.width:
                yield d, nr, nc

    def _bfs_path_pickle_cells(self, start_cell: Cell, goal_cell: Cell):
        # BFS in ENV grid, convert to pickle Cells at the end
        sr_env, sc_env = start_cell.coordinates[1], start_cell.coordinates[0]
        gr_env, gc_env = goal_cell.coordinates[1], goal_cell.coordinates[0]

        def nearest_trav_env(r0, c0):
            if self._grid_env[r0, c0] in self._trav:
                return r0, c0
            q = deque([(r0, c0)]); seen = {(r0, c0)}
            while q:
                r, c = q.popleft()
                for dr, dc in [(-1,0),(0,1),(1,0),(0,-1)]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < self.height and 0 <= nc < self.width and (nr, nc) not in seen:
                        if self._grid_env[nr, nc] in self._trav:
                            return nr, nc
                        seen.add((nr, nc)); q.append((nr, nc))
            return r0, c0

        sr_env, sc_env = nearest_trav_env(sr_env, sc_env)
        gr_env, gc_env = nearest_trav_env(gr_env, gc_env)

        q = deque([(sr_env, sc_env)])
        parent = {(sr_env, sc_env): None}
        rev = {Direction.N: Direction.S, Direction.S: Direction.N,
               Direction.E: Direction.W, Direction.W: Direction.E}

        while q:
            r, c = q.popleft()
            if (r, c) == (gr_env, gc_env):
                break
            for d, nr, nc in self._neighbors_env(r, c):
                if self._grid_env[nr, nc] not in self._trav:
                    continue
                cur_cell  = self._cells_env[c][r]
                next_cell = self._cells_env[nc][nr]
                if d not in cur_cell.open_walls or rev[d] not in next_cell.open_walls:
                    continue
                if (nr, nc) not in parent:
                    parent[(nr, nc)] = (r, c)
                    q.append((nr, nc))

        if (gr_env, gc_env) not in parent:
            return []

        # Rebuild path as Cells with PICKLE coordinates
        path = []
        cur = (gr_env, gc_env)
        while cur is not None:
            r_env, c_env = cur
            row_pkl, col_pkl = c_env, r_env  # env->pickle
            path.append(Cell(row_pkl, col_pkl))
            cur = parent[cur]
        path.reverse()
        return path


class MazeSolver:
    def solve(self, maze: Maze):
        return maze._bfs_path_pickle_cells(maze.start_cell, maze.end_cell)


# ---------------- Your API (axes = pickle space, Quadrant IV) ----------------

class Maze_Environment():
    def __init__(self, width, height, trace_length=5):
        self.maze = Maze(map_pkl=MAP_PKL)
        self.pkl_cols = self.maze.pkl_cols  # 8
        self.pkl_rows = self.maze.pkl_rows  # 12

        self.solver = MazeSolver()
        self.path = self.solver.solve(self.maze)
        self.maze.path = self.path
        self.agent_cell = self.maze.start_cell        # (row, col) in pickle space
        self.num_actions = 4
        self.path_history = []
        self.trace_length = trace_length
        self.reward_trace = self.calculate_reward_trace()

    def calculate_reward_trace(self):
        # Reward trace kept in PICKLE axes (row, col)
        rt = np.full((self.pkl_rows, self.pkl_cols), np.inf)
        goal_row, goal_col = self.maze.end_cell.coordinates
        queue = deque([((goal_row, goal_col), 0)])
        visited = set()
        while queue:
            (row_pkl, col_pkl), dist = queue.popleft()
            if (row_pkl, col_pkl) in visited or dist > self.trace_length:
                continue
            visited.add((row_pkl, col_pkl))
            rt[row_pkl, col_pkl] = dist

            r_env, c_env = col_pkl, row_pkl  # pickle->env
            for d, (dr, dc) in {Direction.N:(-1,0), Direction.E:(0,1),
                                Direction.S:(1,0),  Direction.W:(0,-1)}.items():
                nr_env, nc_env = r_env + dr, c_env + dc
                if 0 <= nr_env < self.maze.height and 0 <= nc_env < self.maze.width:
                    cur_cell = self.maze._cells_env[c_env][r_env]
                    nxt_cell = self.maze._cells_env[nc_env][nr_env]
                    rev = {Direction.N: Direction.S, Direction.S: Direction.N,
                           Direction.E: Direction.W, Direction.W: Direction.E}
                    if (self.maze._grid_env[nr_env, nc_env] in self.maze._trav and
                        d in cur_cell.open_walls and rev[d] in nxt_cell.open_walls):
                        nr_pkl, nc_pkl = nc_env, nr_env  # env->pickle
                        queue.append(((nr_pkl, nc_pkl), dist + 1))

        finite = rt != np.inf
        max_dist = np.max(rt[finite]) if np.any(finite) else 0.0
        rt = max_dist - rt
        rt[rt > self.trace_length] = 0
        rt[~finite] = 0
        return rt

    def plot(self, agent_coords, q_table: dict, state_behavior: np.ndarray, ax=None,
             show_map: bool = False, show_walls: bool = False):
        """
        Quadrant IV plotting in PICKLE axes:
          - origin top-left
          - x = column (0..7) to the right
          - y = row    (0..11) downward
          - Path (red), Agent (blue), Target (green)
          - If show_map=True: grayscale background from pickle map (origin='upper')
          - If show_walls=True: draw S/E walls

        Pass agent_coords AS (row, col) in PICKLE space.
        """
        if ax is None:
            fig, ax = plt.subplots()

        agent_row, agent_col = agent_coords

        # Background grayscale in pickle orientation (origin TOP)
        if show_map:
            ax.imshow(
                self.maze._grid_pkl,     # (rows=12, cols=8)
                cmap='gray',
                interpolation='nearest',
                origin='upper'           # <-- Quadrant IV style (y down)
            )

        # Optional: wall lines in pickle axes (works with y-down since we use row±0.5)
        if show_walls:
            # Outer box
            ax.plot([-0.5, self.pkl_cols-0.5], [-0.5, -0.5], color='black')
            ax.plot([-0.5, self.pkl_cols-0.5], [self.pkl_rows-0.5, self.pkl_rows-0.5], color='black')
            ax.plot([-0.5, -0.5], [-0.5, self.pkl_rows-0.5], color='black')
            ax.plot([self.pkl_cols-0.5, self.pkl_cols-0.5], [-0.5, self.pkl_rows-0.5], color='black')

            for row in range(self.pkl_rows):
                for col in range(self.pkl_cols):
                    cell = self.maze[row, col]  # Cell(row,col)
                    # South wall (line below the cell, i.e., toward larger row)
                    if Direction.S not in cell.open_walls:
                        ax.plot([col-0.5, col+0.5], [row+0.5, row+0.5], color='black', linewidth=1)
                    # East wall (line right of the cell, i.e., toward larger col)
                    if Direction.E not in cell.open_walls:
                        ax.plot([col+0.5, col+0.5], [row-0.5, row+0.5], color='black', linewidth=1)

        # Path (red), plotted at (x=col, y=row)
        for cell in self.maze.path:
            row, col = cell.coordinates
            ax.plot(col, row, 'ro')

        # Target (green)
        t_row, t_col = self.maze.end_cell.coordinates
        ax.plot(t_col, t_row, 'go')

        # Agent (blue)
        ax.plot(agent_col, agent_row, 'bo')

        # Axes limits + aspect in Quadrant IV (y down)
        ax.set_xlim(-0.5, self.pkl_cols - 0.5)  # x: columns 0..7
        ax.set_ylim(-0.5, self.pkl_rows - 0.5)  # temporary
        ax.set_ylim(self.pkl_rows - 0.5, -0.5)  # invert y so 0 at TOP
        ax.set_aspect('equal')

        ax.set_xticks(range(self.pkl_cols))
        ax.set_yticks(range(self.pkl_rows))
        ax.set_xlabel("x = column (pickle)")
        ax.set_ylabel("y = row (pickle)  [downward]")
        return ax

    def reset(self, start_coords=None):
        # start_coords expected as (row, col) in PICKLE space
        if start_coords is not None:
            self.agent_cell = self.maze[start_coords]
        else:
            self.agent_cell = self.maze.start_cell
        self.path_history = []
        return self.agent_cell, {}

    def step(self, action):
        # Actions move using ENV connectivity; coordinates handled in PICKLE space.
        if action == 0: action = Direction.N
        elif action == 1: action = Direction.E
        elif action == 2: action = Direction.S
        elif action == 3: action = Direction.W

        cur = self.agent_cell
        r_env, c_env = cur.coordinates[1], cur.coordinates[0]  # pickle->env
        if action not in self.maze._cells_env[c_env][r_env].open_walls:
            self.path_history.append((cur.coordinates, -1, False, action))
            return cur, -1, False, {}

        # Move in ENV indices, then map back to PICKLE coords
        if action == Direction.N: r2, c2 = r_env-1, c_env
        elif action == Direction.E: r2, c2 = r_env,   c_env+1
        elif action == Direction.S: r2, c2 = r_env+1, c_env
        else: r2, c2 = r_env, c_env-1
        r2 = int(np.clip(r2, 0, self.maze.height-1)); c2 = int(np.clip(c2, 0, self.maze.width-1))
        new_row, new_col = c2, r2  # env->pickle
        self.agent_cell = self.maze[new_row, new_col]

        if self.agent_cell == self.maze.end_cell:
            self.path_history.append((self.agent_cell.coordinates, 1, True, action))
            return self.agent_cell, 1, True, {}
        else:
            prev_trace = self.reward_trace[cur.coordinates]
            new_trace  = self.reward_trace[self.agent_cell.coordinates]
            reward = 1 if new_trace > prev_trace else 0
            self.path_history.append((self.agent_cell.coordinates, reward, False, action))
            return self.agent_cell, reward, False, {}

    def save(self, filename):
        with open(filename, 'wb') as f:
            pkl.dump(self, f)


class Grid_Cell_Maze_Environment(Maze_Environment):
    def __init__(self, width, height, in_spikes, trace_length=5, load_from=None):
        if load_from is not None:
            with open(load_from, 'rb') as f:
                super().__init__(width, height, trace_length)
                obj_data = pkl.load(f)
                self.__dict__.update(obj_data.__dict__)
        else:
            super().__init__(width, height, trace_length)
        self.reward_trace = self.calculate_reward_trace()
        self.samples = in_spikes

    def reset(self, start_coords=None):
        cell, info = super().reset(start_coords=start_coords)
        return self.state_to_grid_cell_spikes(cell), cell.coordinates, info

    def step(self, action):
        obs, reward, done, info = super().step(action)
        coords = obs.coordinates
        obs = self.state_to_grid_cell_spikes(obs)
        return obs, reward, done, coords

    def state_to_grid_cell_spikes(self, cell):
        return self.samples[cell.coordinates]


# -------------------------------- Demo run --------------------------------
if __name__ == '__main__':
    np.random.seed(1)

    # Sanity: the FILE is 12x8 (pickle space)
    with open(MAP_PKL, 'rb') as f:
        d = pkl.load(f)
    assert d["map"].shape == (12, 8), f"Your pickle map is {d['map'].shape}, expected (12, 8)"

    env = Maze_Environment(width=8, height=12, trace_length=3)  # width/height kept for API compat

    # Agent & Target in PICKLE coordinates (row, col)
    agent_rc = env.agent_cell.coordinates
    target_rc = env.maze.end_cell.coordinates
    print("Agent (row, col)  [pickle axes]:", agent_rc)
    print("Target (row, col) [pickle axes]:", target_rc)

    # Plot with PICKLE axes in Quadrant IV orientation; turn on map + walls
    ax = env.plot(agent_coords=agent_rc, q_table=None, state_behavior=None,
                  show_map=True, show_walls=True)
    plt.savefig('maze_q4_with_map_and_walls.png', dpi=200, bbox_inches='tight')
    plt.close()

    # Only dots (optional)
    ax = env.plot(agent_coords=agent_rc, q_table=None, state_behavior=None,
                  show_map=False, show_walls=False)
    plt.savefig('maze_q4_only_dots.png', dpi=200, bbox_inches='tight')
    plt.close()
