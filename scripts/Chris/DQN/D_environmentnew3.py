# maze_env_from_pkl_identical_plot.py
# Uses dana_map_semantic_12x8.pkl (map shape = 12 rows, 8 cols).
# Axis convention for plotting (Dana-style):
#   x-axis = rows (0..7) -> right
#   y-axis = cols (0..11) -> down
# Plot markers: start 'go', end 'bo', path 'ro', agent 'yo'
# Q-table keys: (column, row); reward_trace returns .T

import pickle as pkl
from collections import deque
from enum import Enum
import numpy as np
import matplotlib.pyplot as plt

MAP_PKL = "dana_map_semantic_12x8v2.pkl"  # expects keys: map, rcv_location, target_location

# ---------------- Minimal stand-ins (mirror labyrinth.* behavior) ----------------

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
    Build graph from pickle (12x8) by TRANSPOSE to 8x12 internally.
    Traversable values: 0 and 255. Buildings 1..12 are walls.
    Pickle coords (row, col) -> Cells (x=row, y=col).
    """
    def __init__(self, map_pkl: str = MAP_PKL, traversable_values=(0, 255)):
        with open(map_pkl, "rb") as f:
            data = pkl.load(f)

        grid_pkl = np.array(data["map"], dtype=np.uint8)   # (12 rows, 8 cols)
        assert grid_pkl.shape == (12, 8), f"Expected (12,8); got {grid_pkl.shape}"

        grid = grid_pkl.T                 # (8, 12) -> H(rows)=8, W(cols)=12
        H, W = grid.shape

        self.width, self.height = W, H    # width=12 (cols), height=8 (rows)
        self._grid_vals = grid
        self._trav = set(int(v) for v in traversable_values)

        # Anchors from pickle (row, col) => Cell(x=row, y=col)
        s_y, s_x = map(int, data["rcv_location"])
        g_y, g_x = map(int, data["target_location"])
        self.start_cell = Cell(s_y, s_x)
        self.end_cell   = Cell(g_y, g_x)

        # Build cell grid [x][y]
        self._cells = [[Cell(x, y) for y in range(H)] for x in range(W)]

        def inb(y, x): return 0 <= y < H and 0 <= x < W

        # Open walls for traversable cells (4-neighborhood)
        for y in range(H):
            for x in range(W):
                if grid[y, x] not in self._trav:
                    continue
                c = self._cells[x][y]
                if inb(y-1, x) and grid[y-1, x] in self._trav: c.open_walls.add(Direction.N)
                if inb(y, x+1) and grid[y, x+1] in self._trav: c.open_walls.add(Direction.E)
                if inb(y+1, x) and grid[y+1, x] in self._trav: c.open_walls.add(Direction.S)
                if inb(y, x-1) and grid[y, x-1] in self._trav: c.open_walls.add(Direction.W)

        # If start/goal sit on a building, bridge them to adjacent traversable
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

        # Shortest path start->goal
        self.path = self._bfs_path(self.start_cell, self.end_cell)

        # Fallback: snap to nearest traversable if needed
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

# ---------------- Environment matching reference plotting/Q-table ----------------

class Maze_Environment():
    def __init__(self, width, height, trace_length=5):
        # Real size comes from pickle
        self.maze = Maze(map_pkl=MAP_PKL)
        self.width, self.height = self.maze.width, self.maze.height  # width=12 (cols), height=8 (rows)
        self.solver = MazeSolver()
        self.path = self.solver.solve(self.maze)
        self.maze.path = self.path
        self.agent_cell = self.maze.start_cell
        self.num_actions = 4
        self.path_history = []
        self.trace_length = trace_length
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

    def plot(self, agent_coords, q_table: dict, state_behavior: np.ndarray, ax=None):
        if ax is None:
            fig, ax = plt.subplots()

        # Transpose agent coordinates so (x,y)->(row,col)
        agent_coords = agent_coords[::-1]

        # Box around maze (we draw in (row=x, col=y) space)
        ax.plot([-0.5, self.height-0.5], [-0.5, -0.5], color='black', zorder=2)
        ax.plot([-0.5, self.height-0.5], [self.width-0.5, self.width-0.5], color='black', zorder=2)
        ax.plot([-0.5, -0.5], [-0.5, self.width-0.5], color='black', zorder=2)
        ax.plot([self.height-0.5, self.height-0.5], [-0.5, self.width-0.5], color='black', zorder=2)

        # Plot maze contents
        for row in range(self.height):       # x-axis (0..7)
            for column in range(self.width): # y-axis (0..11)
                cell = self.maze[column, row]  # transpose access

                # Start / End / Path
                #if cell == self.maze.start_cell:
                    #ax.plot(row, column, 'ro', markersize=7, zorder=3)
                if cell == self.maze.end_cell:
                    ax.plot(row, column, 'go', markersize=7, zorder=3)   # ensure target visible
                #elif cell in self.maze.path:
                   #ax.plot(row, column, 'ro', markersize=4, zorder=2.5)

                # Walls (S/E)
                if Direction.S not in cell.open_walls:
                    ax.plot([row-0.5, row+0.5], [column+0.5, column+0.5], color='black', zorder=2)
                if Direction.E not in cell.open_walls:
                    ax.plot([row+0.5, row+0.5], [column-0.5, column+0.5], color='black', zorder=2)

                # Q-table overlay: keys are (column, row)
                #if q_table is not None:
                    #if (column, row) in q_table:
                        #q_values = np.asarray(q_table[(column, row)]).flatten()
                    #else:
                        #q_values = np.zeros(self.num_actions)
                    #if q_values.size >= 4:
                        # Y-down: bottom is +0.4, top is -0.4
                        #ax.text(row,     column + 0.4, f'{q_values[0]:.2f}S', ha='center', va='center', zorder=4)
                        #ax.text(row+0.4, column,       f'{q_values[1]:.2f}E', ha='center', va='center', rotation=90, zorder=4)
                        #ax.text(row,     column - 0.4, f'{q_values[2]:.2f}N', ha='center', va='center', zorder=4)
                        #ax.text(row-0.4, column,       f'{q_values[3]:.2f}W', ha='center', va='center', rotation=90, zorder=4)

                # Optional state_behavior overlay
                if state_behavior is not None:
                    activity = state_behavior[column, row]
                    ax.text(row,     column - 0.2, f'{activity[0]}', ha='center', va='center', zorder=4)  # top (N)
                    ax.text(row+0.2, column,       f'{activity[1]}', ha='center', va='center', zorder=4)  # right (E)
                    ax.text(row,     column + 0.2, f'{activity[2]}', ha='center', va='center', zorder=4)  # bottom (S)
                    ax.text(row-0.2, column,       f'{activity[3]}', ha='center', va='center', zorder=4)  # left (W)

        # Plot agent
        ax.plot(agent_coords[0], agent_coords[1], 'bo', markersize=7, zorder=3)

        # Dana-style axes: x (rows) 0..7 right, y (cols) 0..11 down
        ax.set_xlabel("X (rows: 0..7)")
        ax.set_ylabel("Y (cols: 0..11)")
        ax.set_xlim(-0.5, self.height - 0.5)          # x uses 'row' -> height
        ax.set_ylim(self.width - 0.5, -0.5)           # flip Y so 0 at top, uses 'column' -> width
        ax.set_xticks(range(self.height))             # 0..7
        ax.set_yticks(range(self.width))              # 0..11
        ax.set_aspect('equal', adjustable='box')
        ax.grid(False)

        return ax

    def reset(self, start_coords=None):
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
            # reward_trace indexed [row][col] after .T; coords[::-1] -> (row, col)
            # reward_trace is transposed -> shape (width, height), so index with (x, y)
            prev_trace = self.reward_trace[prev_cell.coordinates]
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
        x, y = cell.coordinates
        S = self.samples

    # Mapping {(x,y): spikes}
        if isinstance(S, dict):
            return S.get((x, y))

    # Torch tensor grid: S[x, y] -> (time, neurons)
        try:
            import torch
            if torch.is_tensor(S):
                return S[x, y]
        except Exception:
            pass

    # Numpy array grid: S[x, y] -> (time, neurons) or similar
        if isinstance(S, np.ndarray):
            return S[x, y]

    # Generic indexing fallback
        try:
            return S[x, y]
        except Exception:
            return None


# ---------------- Demo run ----------------
if __name__ == '__main__':
    with open(MAP_PKL, 'rb') as f:
        d = pkl.load(f)
    assert d["map"].shape == (12, 8), f"Your pickle map is {d['map'].shape}, expected (12, 8)"

    env = Maze_Environment(width=12, height=8, trace_length=3)

    # Demo Q-table entries so values are visible in the PNG
    q_table = {
        (0, 0): np.array([0.10, 0.60, 0.20, 0.00]),   # at (column=0, row=0)
        (5, 3): np.array([0.25, 0.50, 0.10, 0.05]),
    }

    ax = env.plot(agent_coords=env.agent_cell.coordinates,
                  q_table=q_table,
                  state_behavior=None)
    plt.title("Dana-style axes (x: 0..7 right, y: 0..11 down)")
    plt.savefig('maze_from_pkl_identical.png', dpi=200, bbox_inches='tight')
    plt.close()
