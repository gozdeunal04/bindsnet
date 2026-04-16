# env_from_pkl_exact_axes.py
# Load EXACT PKL (no regeneration), build env, and plot with correct cell aspect.
# Backward-compatible class names & signatures for use in your simulation.

import pickle as pkl
from collections import deque
from enum import Enum
import numpy as np
import matplotlib.pyplot as plt

# ---------- Point to YOUR PKL ----------
MAP_PKL = "dana_map_semantic_12x8v2.pkl"   # <- set this to your exact file

# ---------- Load PKL EXACTLY and preview some info ----------
with open(MAP_PKL, "rb") as f:
    DATA = pkl.load(f)

small_map       = np.array(DATA["map"], dtype=np.uint8)      # expected (12, 8)
rcv_location    = tuple(map(int, DATA["rcv_location"]))      # (row, col)
target_location = tuple(map(int, DATA["target_location"]))   # (row, col)
assert small_map.shape == (12, 8), f"Expected (12,8), got {small_map.shape}"

print("Loaded:", MAP_PKL)
print("  map.shape:", small_map.shape, "unique:", np.unique(small_map))
print("  RCV:", rcv_location, "Target:", target_location)

# ---------- Environment (names & signatures kept stable) ----------
class Direction(Enum):
    N = 0
    E = 1
    S = 2
    W = 3

class Cell:
    __slots__ = ("coordinates", "open_walls")
    def __init__(self, x: int, y: int):
        # store as (x, y) = (col, row)
        self.coordinates = (int(x), int(y))
        self.open_walls = set()
    def __eq__(self, other): return isinstance(other, Cell) and self.coordinates == other.coordinates
    def __hash__(self): return hash(self.coordinates)
    def __repr__(self): return f"Cell{self.coordinates}"

class Maze:
    """
    Uses the already-loaded DATA (or file path).
    Internal grid = map.T (shape (8 rows, 12 cols)) to match Dana axes:
        x-axis = rows (0..7) → right
        y-axis = cols (0..11) → down
    Traversable values = {0, 255}.
    """
    def __init__(self, data_obj=None, map_pkl: str = None, traversable_values=(0, 255)):
        if data_obj is None:
            with open(map_pkl or MAP_PKL, "rb") as f:
                data_obj = pkl.load(f)

        grid_pkl = np.array(data_obj["map"], dtype=np.uint8)  # (12, 8)
        assert grid_pkl.shape == (12, 8), f"Expected (12,8); got {grid_pkl.shape}"

        grid = grid_pkl.T                                     # (8, 12)
        H, W = grid.shape

        self.width, self.height = W, H        # width=12 (cols), height=8 (rows)
        self._grid_vals = grid
        self._trav = set(int(v) for v in traversable_values)

        # Anchors from pickle (row, col) => Cell(x=row, y=col)
        s_y, s_x = map(int, data_obj["rcv_location"])
        g_y, g_x = map(int, data_obj["target_location"])
        self.start_cell = Cell(s_y, s_x)
        self.end_cell   = Cell(g_y, g_x)

        # Build cell grid [x][y]
        self._cells = [[Cell(x, y) for y in range(H)] for x in range(W)]

        def inb(y, x): return 0 <= y < H and 0 <= x < W

        # Open walls for traversable cells (bitmap-based)
        for y in range(H):
            for x in range(W):
                if grid[y, x] not in self._trav:
                    continue
                c = self._cells[x][y]
                if inb(y-1, x) and grid[y-1, x] in self._trav: c.open_walls.add(Direction.N)
                if inb(y, x+1) and grid[y, x+1] in self._trav: c.open_walls.add(Direction.E)
                if inb(y+1, x) and grid[y+1, x] in self._trav: c.open_walls.add(Direction.S)
                if inb(y, x-1) and grid[y, x-1] in self._trav: c.open_walls.add(Direction.W)

        # Bridge if anchor sits on a non-traversable cell
        def bridge_anchor(cell: Cell):
            x, y = cell.coordinates
            if grid[y, x] in self._trav and self._cells[x][y].open_walls:
                return
            rev = {Direction.N: Direction.S, Direction.S: Direction.N,
                   Direction.E: Direction.W, Direction.W: Direction.E}
            for d, (dy, dx) in {Direction.N:(-1,0), Direction.E:(0,1),
                                Direction.S:(1,0),  Direction.W:(0,-1)}.items():
                ny, nx = y + dy, x + dx
                if inb(ny, nx) and grid[ny, nx] in self._trav:
                    self._cells[x][y].open_walls.add(d)
                    self._cells[nx][ny].open_walls.add(rev[d])

        bridge_anchor(self.start_cell)
        bridge_anchor(self.end_cell)

        # Shortest path (BFS)
        self.path = self._bfs_path(self.start_cell, self.end_cell)

        # Fallback: snap anchors to nearest traversable if no path
        if not self.path:
            def nearest_trav(cell: Cell):
                y0, x0 = cell.coordinates[1], cell.coordinates[0]
                seen = {(y0, x0)}
                q = deque([(y0, x0)])
                while q:
                    y, x = q.popleft()
                    if inb(y, x) and grid[y, x] in self._trav:
                        return self._cells[x][y]
                    for dy, dx in [(-1,0),(0,1),(1,0),(0,-1)]:
                        ny, nx = y+dy, x+dx
                        if inb(ny, nx) and (ny, nx) not in seen:
                            seen.add((ny, nx)); q.append((ny, nx))
                return cell
            self.start_cell = nearest_trav(self.start_cell)
            self.end_cell   = nearest_trav(self.end_cell)
            self.path = self._bfs_path(self.start_cell, self.end_cell)

    def __getitem__(self, key):
        x, y = key
        return self._cells[x][y]

    def neighbor(self, cell: Cell, direction: Direction) -> Cell:
        x, y = cell.coordinates
        if direction == Direction.N: ny, nx = y-1, x
        elif direction == Direction.E: ny, nx = y,   x+1
        elif direction == Direction.S: ny, nx = y+1, x
        else: ny, nx = y, x-1
        ny = int(np.clip(ny, 0, self.height-1)); nx = int(np.clip(nx, 0, self.width-1))
        return self._cells[nx][ny]

    def _bfs_path(self, start: Cell, goal: Cell):
        q = deque([start]); parent = {start: None}
        rev = {Direction.N: Direction.S, Direction.S: Direction.N,
               Direction.E: Direction.W, Direction.W: Direction.E}
        while q:
            cur = q.popleft()
            if cur == goal: break
            for d in (Direction.N, Direction.E, Direction.S, Direction.W):
                if d not in cur.open_walls: continue
                nxt = self.neighbor(cur, d)
                if rev[d] not in nxt.open_walls: continue  # require two-way openness
                if nxt not in parent:
                    parent[nxt] = cur
                    q.append(nxt)
        if goal not in parent:
            return []
        path = []
        cur = goal
        while cur is not None:
            path.append(cur)
            cur = parent[cur]
        return list(reversed(path))

class MazeSolver:
    def solve(self, maze: Maze):
        return maze._bfs_path(maze.start_cell, maze.end_cell)

class Maze_Environment:
    """
    Backward-compatible constructor:
    - accepts and ignores legacy width/height kwargs
    - supports data_obj=... and/or map_pkl="..."
    """
    def __init__(self, *args, trace_length=5, data_obj=None, map_pkl=None, **kwargs):
        # swallow legacy args
        kwargs.pop("width", None)
        kwargs.pop("height", None)

        self.trace_length = int(trace_length)
        self.maze = Maze(data_obj=data_obj, map_pkl=map_pkl or MAP_PKL)
        self.width, self.height = self.maze.width, self.maze.height  # (12, 8)

        self.solver = MazeSolver()
        self.path = self.solver.solve(self.maze)
        self.maze.path = self.path
        self.agent_cell = self.maze.start_cell
        self.num_actions = 4
        self.path_history = []
        self.reward_trace = self.calculate_reward_trace()

    def set_goal(self, goal_xy):
        """Set a new goal (x, y), recompute path and reward trace."""
        try:
            # goal_xy assumed (x, y)
            self.maze.end_cell = self.maze[goal_xy]
        except Exception:
            # fallback build if direct indexing fails
            self.maze.end_cell = type(self.maze.start_cell)(int(goal_xy[0]), int(goal_xy[1]))
        self.path = self.solver.solve(self.maze)
        self.maze.path = self.path
        self.reward_trace = self.calculate_reward_trace()

    def calculate_reward_trace(self):
        reward_trace = np.full((self.height, self.width), np.inf)
        goal = self.maze.end_cell.coordinates  # (x, y)
        queue = deque([(goal, 0)])
        visited = set()
        while queue:
            (x, y), dist = queue.popleft()
            if (x, y) in visited or dist > self.trace_length:
                continue
            visited.add((x, y))
            reward_trace[y, x] = dist
            for direction in Direction:
                if direction in self.maze[x, y].open_walls:
                    neighbor = self.maze.neighbor(self.maze[x, y], direction)
                    queue.append((neighbor.coordinates, dist + 1))
        finite = reward_trace != np.inf
        max_dist = np.max(reward_trace[finite]) if np.any(finite) else 0.0
        reward_trace = max_dist - reward_trace
        reward_trace[reward_trace > self.trace_length] = 0
        reward_trace[~finite] = 0
        return reward_trace.T  # [row][col]

    def plot(self, agent_coords, q_table=None, state_behavior=None, ax=None,
             show_grid=True, show_walls=True, show_goal=False):
        if ax is None:
            fig, ax = plt.subplots()

        # Agent (x,y) -> (row,col)
        agent_rc = agent_coords[::-1]

        # Show EXACT PKL bitmap with correct cell aspect
        grid = self.maze._grid_vals  # (rows=8, cols=12)
        ax.imshow(
            grid.T,  # transpose is crucial to make x-span=8, y-span=12
            cmap="gray", origin="upper", interpolation="nearest",
            vmin=0, vmax=255,
            extent=[-0.5, self.height - 0.5, self.width - 0.5, -0.5]
        )

        # Optional: wall strokes from bitmap boundaries (readability)
        if show_walls:
            trav = self.maze._trav
            for row in range(self.height):       # 0..7 (x)
                for col in range(self.width):    # 0..11 (y)
                    # South edge
                    if row + 1 < self.height:
                        if not (grid[row, col] in trav and grid[row + 1, col] in trav):
                            ax.plot([row - 0.5, row + 0.5], [col + 0.5, col + 0.5], color='black', linewidth=1, zorder=2)
                    # East edge
                    if col + 1 < self.width:
                        if not (grid[row, col] in trav and grid[row, col + 1] in trav):
                            ax.plot([row + 0.5, row + 0.5], [col - 0.5, col + 0.5], color='black', linewidth=1, zorder=2)

        # Markers (goal hidden by default)
        gx, gy = self.maze.end_cell.coordinates
        if show_goal:
            ax.plot(gy, gx, 'go', markersize=7, zorder=3)  # goal
        ax.plot(agent_rc[0], agent_rc[1], 'bo', markersize=7, zorder=3)  # agent

        # Frame + axes (Dana-style)
        ax.plot([-0.5, self.height - 0.5], [-0.5, -0.5], color='black', zorder=2)
        ax.plot([-0.5, self.height - 0.5], [self.width - 0.5, self.width - 0.5], color='black', zorder=2)
        ax.plot([-0.5, -0.5], [-0.5, self.width - 0.5], color='black', zorder=2)
        ax.plot([self.height - 0.5, self.height - 0.5], [-0.5, self.width - 0.5], color='black', zorder=2)

        ax.set_xlabel("X (rows: 0..7)")
        ax.set_ylabel("Y (cols: 0..11)")
        ax.set_xlim(-0.5, self.height - 0.5)
        ax.set_ylim(self.width - 0.5, -0.5)
        ax.set_xticks(range(self.height))
        ax.set_yticks(range(self.width))
        ax.set_aspect('equal', adjustable='box')

        # Optional minor grid to visualize cell lines
        if show_grid:
            ax.set_xticks(np.arange(-0.5, self.height, 1), minor=True)
            ax.set_yticks(np.arange(-0.5, self.width, 1), minor=True)
            ax.grid(which='minor', color='black', linewidth=0.8)
            ax.tick_params(which='both', length=0)
            ax.set_xticklabels([]); ax.set_yticklabels([])

        # Ignore q_table/state_behavior for drawing, but keep signature compatible
        return ax

    def reset(self, start_coords=None, goal_coords=None):
        # Optionally update goal before placing the agent
        if goal_coords is not None:
            self.set_goal(goal_coords)

        if start_coords is not None:
            self.agent_cell = self.maze[start_coords]
        else:
            self.agent_cell = self.maze.start_cell
        self.path_history = []
        return self.agent_cell, {}

    def step(self, action):
        if action == 0: action = Direction.N
        elif action == 1: action = Direction.E
        elif action == 2: action = Direction.S
        elif action == 3: action = Direction.W
        else: raise ValueError("action must be 0..3")

        if action not in self.agent_cell.open_walls:
            self.path_history.append((self.agent_cell.coordinates, -1, False, action))
            return self.agent_cell, -1, False, {}

        prev_cell = self.agent_cell
        self.agent_cell = self.maze.neighbor(self.agent_cell, action)
        if self.agent_cell == self.maze.end_cell:
            self.path_history.append((self.agent_cell.coordinates, 1, True, action))
            return self.agent_cell, 1, True, {}
        else:
            prev_trace = self.reward_trace[prev_cell.coordinates]
            new_trace  = self.reward_trace[self.agent_cell.coordinates]
            reward = 1 if new_trace > prev_trace else 0
            self.path_history.append((self.agent_cell.coordinates, reward, False, action))
            return self.agent_cell, reward, False, {}

# Keep older code working
DanaMaze = Maze_Environment

# Optional GC-compatible env (only if your sim needs it)
class Grid_Cell_Maze_Environment(Maze_Environment):
    def __init__(self, width=None, height=None, in_spikes=None, trace_length=5, load_from=None, data_obj=None, map_pkl=None):
        # width/height accepted but ignored (map dictates size)
        super().__init__(trace_length=trace_length, data_obj=data_obj, map_pkl=map_pkl or MAP_PKL)
        self.reward_trace = self.calculate_reward_trace()
        self.samples = in_spikes
        if load_from is not None:
            try:
                with open(load_from, 'rb') as f:
                    obj_data = pkl.load(f)
                self.__dict__.update(obj_data.__dict__)
            except FileNotFoundError:
                pass

    def reset(self, start_coords=None, goal_coords=None):
        cell, info = super().reset(start_coords=start_coords, goal_coords=goal_coords)
        return self.state_to_grid_cell_spikes(cell), cell.coordinates, info

    def step(self, action):
        obs, reward, done, info = super().step(action)
        coords = obs.coordinates
        spikes = self.state_to_grid_cell_spikes(obs)
        return spikes, reward, done, coords

    def state_to_grid_cell_spikes(self, cell):
        x, y = cell.coordinates
        S = self.samples
        if isinstance(S, dict):
            return S.get((x, y))
        try:
            import torch
            if torch.is_tensor(S):
                return S[x, y]
        except Exception:
            pass
        try:
            return S[x, y]
        except Exception:
            return None

# ---------- Demo: sanity check and plot ----------
if __name__ == "__main__":
    # Backward-compatible construction works:
    env = DanaMaze(width=12, height=8, trace_length=3, data_obj=DATA)

    # Sanity: env grid (8x12) transposed back to (12,8) must equal PKL exactly
    identical = np.array_equal(env.maze._grid_vals.T, small_map)
    print("PKL == env_grid.T ?", identical)

    ax = env.plot(agent_coords=env.agent_cell.coordinates,
                  q_table=None, state_behavior=None,
                  show_grid=True, show_walls=True, show_goal=False)  # goal hidden
    plt.title("Environment view (exact PKL data, correct cell aspect)")
    plt.savefig("ENV_from_exact_PKL.png", dpi=200, bbox_inches="tight")
    plt.show()
