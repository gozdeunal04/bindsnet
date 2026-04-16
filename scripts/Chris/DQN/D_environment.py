import numpy as np

class D_environment:
    def __init__(self, overhead_map, in_spikes=None, trace_length=5, rcv_spawn=None, target_location=None):
        self.map = overhead_map
        self.spikes = in_spikes  # Optional, for compatibility with STDP-Q
        self.trace_length = trace_length
        self.height, self.width = self.map.shape
        self.traversable = 255  # Define what value means "can walk"

        # Clip RCV spawn to map boundaries
        if rcv_spawn:
            self.rcv_start = (
                min(self.height - 1, max(0, rcv_spawn[0])),
                min(self.width - 1, max(0, rcv_spawn[1]))
            )
        else:
            self.rcv_start = (0, 0)

        # Clip target location to map boundaries
        if target_location:
            self.target = (
                min(self.height - 1, max(0, target_location[0])),
                min(self.width - 1, max(0, target_location[1]))
            )
        else:
            self.target = (0, 0)

        self.agent_pos = self.rcv_start
        self.height, self.width = self.map.shape
        self.traversable = 255  # Define what value means "can walk"

    def reset(self):
        height, width = self.map.shape

        # Ensure agent and target are not on the same cell
        while True:
            self.agent_pos = (np.random.randint(height), np.random.randint(width))
            self.target = (np.random.randint(height), np.random.randint(width))
            if self.agent_pos != self.target:
                break

        return tuple(self.agent_pos)



    def step(self, action):
    # Define action directions: [up, down, left, right]
        directions = {
        0: (-1, 0),  # up
        1: (1, 0),   # down
        2: (0, -1),  # left
        3: (0, 1)    # right
        }

        dy, dx = directions.get(action, (0, 0))
        y, x = self.agent_pos
        new_y = np.clip(y + dy, 0, self.map.shape[0] - 1)
        new_x = np.clip(x + dx, 0, self.map.shape[1] - 1)

        self.agent_pos = (new_y, new_x)

    # Reward structure  
        if self.agent_pos == self.target:
            reward = 1.0
            terminated = True
        else:
            reward = -0.01
            terminated = False

        return np.array(self.agent_pos), reward, terminated, tuple(self.agent_pos)

    def render(self):
        # Optional: visualize with matplotlib or just print the coords
        print(f"Agent at {self.agent_pos}, Target at {self.target}")
