# GridWorld Q-Learning

## 1. Project Overview

In this project, I implemented a tabular Q-learning agent that learns to navigate a custom 5×5 GridWorld environment.

The goal is to train the agent to reach a target position while avoiding obstacles. The agent learns through interaction with the environment, receiving rewards or penalties depending on the actions it takes.

I used a Q-table to store the estimated values of state-action pairs and an epsilon-greedy strategy to balance exploration and exploitation.

The project covers the basic reinforcement learning concepts, from designing the environment and implementing the Q-learning algorithm to training the agent, evaluating its performance, and visualizing the learned policy.

## 2. Environment Description

The environment is a 5×5 grid where the agent starts at the top-left position and must reach the bottom-right position.

### Grid Configuration

- **Grid size:** 5×5
- **Starting position:** (0, 0)
- **Goal position:** (4, 4)
- **Obstacles:** (1, 1), (1, 3), (3, 1), (3, 3)
- **Maximum steps per episode:** 100

### State Representation

Each state is represented using its row and column coordinates:

`(row, column)`

For the Q-table, each coordinate is converted into a single integer using:

`state_index = row * number_of_columns + column`

For example, the position (4, 3) is represented by:

`4 * 5 + 3 = 23`

Since the environment contains 25 cells and the agent has four possible actions, the Q-table has a shape of **(25, 4)**.

### Available Actions

The agent can perform four actions:

| Action | Movement |
|---|---|
| 0 | Up |
| 1 | Down |
| 2 | Left |
| 3 | Right |

### Reward System

The reward system is designed to encourage the agent to reach the goal while avoiding obstacles and unnecessary movements.

| Situation | Reward |
|---|---:|
| Reaching the goal | +100 |
| Hitting an obstacle | -10 |
| Moving outside the grid | -5 |
| Normal movement | -1 |

When the agent attempts to move into an obstacle or outside the grid, it remains in its current position and receives the corresponding penalty.

An episode ends when the agent reaches the goal or when the maximum number of steps is reached.

## 3. Q-Learning Algorithm

I used Q-learning, a model-free, off-policy reinforcement learning algorithm, to train the agent.

The agent learns the value of taking an action in a particular state by interacting with the environment and updating its Q-table based on the rewards it receives.

The Q-learning update rule is:

$$
Q(s,a) \leftarrow Q(s,a) + \alpha
\left[r + \gamma \max_{a'} Q(s',a') - Q(s,a)\right]
$$

Where:

- $Q(s,a)$: Current Q-value for the state-action pair.
- $\alpha$: Learning rate.
- $r$: Reward received after taking the action.
- $\gamma$: Discount factor.
- $s'$: Next state.
- $\max_{a'} Q(s',a')$: Highest estimated future Q-value in the next state.

The agent updates its Q-values after every action. When it reaches the goal, the future Q-value is set to zero because there are no further actions to take in the terminal state.

### Exploration and Exploitation

I used an epsilon-greedy strategy to select actions.

- **Exploration:** The agent selects a random action to explore the environment.
- **Exploitation:** The agent selects the action with the highest Q-value based on what it has learned.

At the beginning of training, epsilon is set to 1.0, meaning the agent initially explores the environment. After every episode (not every step), epsilon is decayed multiplicatively and clipped at a floor:

epsilon <- max(min_epsilon, epsilon * epsilon_decay)

With the baseline decay of 0.9995 per episode, epsilon after 1,000 episodes is 0.9995^1000 ≈ 0.61, so the 0.01 floor is not reached during baseline training and the agent is still exploring about 60% of the time at the end. This is why the baseline training reward plateaus near 45 instead of near the greedy return of 93. Evaluation always uses epsilon = 0. A faster decay such as 0.995 reaches the floor after roughly 900 episodes (see the experiments below).


## 4. Hyperparameters

The following hyperparameters were used in the Q-learning implementation:

| Parameter | Value | Description |
|---|---:|---|
| Learning rate (α) | 0.9 | Controls how much new information influences the Q-value |
| Discount factor (γ) | 0.95 | Determines the importance of future rewards |
| Initial epsilon | 1.0 | Initial probability of exploration |
| Epsilon decay | 0.9995 | Controls the rate at which exploration decreases |
| Minimum epsilon | 0.01 | Minimum exploration probability |
| Training episodes | 1,000 | Number of episodes used to train the agent |
| Maximum steps | 100 | Maximum number of steps per episode |
| Random seed | 42 | Used to make the training randomness reproducible |

## 5. Project Structure

The project is organized into separate files to keep the environment, agent, training, evaluation, and visualization logic independent.

```text
gridworld-q-learning/
│
├── environment.py
├── agent.py
├── train.py
├── evaluate.py
├── visualization.py
├── random_baseline.py
│
├── q_table.npy
├── README.md
```

### File Descriptions

- **environment.py:** Defines the GridWorld environment, including its states, actions, obstacles, rewards, and episode termination conditions.

- **agent.py:** Implements the Q-learning agent, including the Q-table, state representation, epsilon-greedy action selection, Q-value updates, and epsilon decay.

- **train.py:** Handles the training process by allowing the agent to interact with the environment over multiple episodes.

- **evaluate.py:** Evaluates the trained agent using its learned Q-table and calculates performance metrics without updating the Q-values.

- **visualization.py:** Extracts the learned policy from the Q-table and displays the agent's preferred actions in the GridWorld.

- **q_table.npy:** Stores the trained Q-table so that the agent can be evaluated and visualized without training again.

## 6. Installation and Execution Instructions

### Requirements

- Python 3
- NumPy
- Matplotlib

### Step 1: Clone the Repository

```bash
git clone https://github.com/Tsion2116/gridworld-q-learning.git
cd gridworld-q-learning
```

### Step 2: Create a Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install numpy matplotlib
```

### Step 4: Train the Agent

Run the training script:

```bash
python3 train.py
```

The agent will interact with the environment for 1,000 episodes and update its Q-table after each action.

After training, the Q-table is saved as `q_table.npy`.

### Step 5: Evaluate the Agent

Run:

```bash
python3 evaluate.py
```

The evaluation script loads the saved Q-table and tests the agent using a greedy policy, without further training.

### Step 6: Visualize the Learned Policy

Run:

```bash
python3 visualization.py
```

The visualization displays the agent's preferred action in each cell, along with the starting position, goal, and obstacles.
## 7. Evaluation Results

After training the agent for 1,000 episodes, I evaluated its performance over 100 episodes.

The evaluation was performed with epsilon set to 0, meaning the agent selected the action with the highest Q-value rather than exploring randomly.

### Evaluation Metrics

| Metric | Result |
|---|---:|
| Number of evaluation episodes | 100 |
| Success rate | 100% |
| Average reward | 93.0 |
| Average steps | 8.0 |

### Results Discussion

The agent achieved a 100% success rate, reaching the goal in all 100 evaluation episodes.

The average reward was 93.0, while the average number of steps was 8.0. Since eight movements are the minimum possible number of steps from the starting position to the goal in this grid, the results indicate that the agent learned an efficient path.

These results show that the agent successfully learned a policy for navigating the environment and avoiding unnecessary movements.

## 8. Visualization

The learned policy is extracted from the Q-table by selecting the action with the highest Q-value for each state.

The visualization uses arrows to represent the agent's preferred actions:

| Symbol | Meaning |
|---|---|
| ↑ | Move Up |
| ↓ | Move Down |
| ← | Move Left |
| → | Move Right |
| S | Starting Position |
| G | Goal Position |
| X | Obstacle |

The visualization provides a way to observe the policy learned by the agent and understand how it chooses actions in different states.

**Learned Policy Visualization**

![Learned Policy](results/learned_policy.png)

## References

Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.