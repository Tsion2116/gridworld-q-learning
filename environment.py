
class GridWorld:

    def __init__(self, rows = 5, cols = 5):

        # Grid configuration
        self.rows = rows
        self.cols = cols
        self.observation_space = self.rows * self.cols

        # Starting and goal positions
        self.start = (0, 0)
        self.goal = (4, 4)

        # Obstacle positions
        self.obstacles = {
            (1, 1),
            (1, 3),
            (3, 1),
            (3, 3)
        }

        # Available actions
        self.actions = {
            0: (-1, 0),  # Up
            1: (1, 0),   # Down
            2: (0, -1),  # Left
            3: (0, 1)    # Right
        }
        self.action_space = len(self.actions)

        # Reward configuration
        self.goal_reward = 100
        self.obstacle_penalty = -10
        self.boundary_penalty = -5
        self.step_penalty = -1

        # Episode configuration
        self.max_steps = 100

        # Current environment state
        self.state = self.start
        self.steps = 0

    def reset(self, start= None):
        if start is None:
            # Return agent to starting position
            self.state = self.start
        else:
            self.state = start

        # Reset episode step counter
        self.steps = 0

        return self.state

    def step(self, action):

        # Get movement associated with the action
        row_change, col_change = self.actions[action]

        # Calculate proposed next position
        current_row, current_col = self.state

        next_position = (
            current_row + row_change,
            current_col + col_change
        )

        # Default reward and termination status
        reward = self.step_penalty
        terminated = False
        truncated = False

        # Check grid boundaries
        row, col = next_position

        if not (0 <= row < self.rows and
                0 <= col < self.cols):

            reward = self.boundary_penalty

        # Check obstacles
        elif next_position in self.obstacles:

            reward = self.obstacle_penalty

        # Check goal
        elif next_position == self.goal:

            self.state = next_position
            reward = self.goal_reward
            terminated = True

        # Normal movement
        else:

            self.state = next_position

        # Count the action taken
        self.steps += 1

        # Check maximum episode length
        if self.steps >= self.max_steps and not terminated:
            truncated = True

        return (
            self.state,
            reward,
            terminated,
            truncated
        )
