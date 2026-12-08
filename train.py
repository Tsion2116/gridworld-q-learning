from environment import GridWorld
from agent import QLearningAgent
import numpy as np
import matplotlib.pyplot as plt
import random
import os

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

env = GridWorld()
agent = QLearningAgent(env)

num_episodes = 1000

episode_rewards = []
episode_steps = []
successes = []

for episode in range(num_episodes):

    state = env.reset()

    episode_reward = 0
    steps = 0

    for step in range(env.max_steps):

        action = agent.choose_action(state)

        next_state, reward, terminated, truncated = env.step(action)

        agent.update(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        episode_reward += reward
        steps += 1

        state = next_state

        if terminated or truncated:
            break

    episode_rewards.append(episode_reward)
    episode_steps.append(steps)
    successes.append(1 if terminated else 0)
    
    agent.decay_epsilon()

np.save("q_table.npy", agent.q_table)

# Calculate moving average reward
window = 50

moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)

# Create results directory
os.makedirs("results", exist_ok=True)

# Plot training rewards
plt.figure(figsize=(10, 5))

plt.plot(
    episode_rewards,
    alpha=0.3,
    label="Episode Reward"
)

plt.plot(
    range(window - 1, len(episode_rewards)),
    moving_average,
    label="50-Episode Moving Average",
    linewidth=2
)

plt.xlabel("Episode")
plt.ylabel("Total Reward")
plt.title("Q-Learning Training Performance")
plt.legend()
plt.grid(True)

plt.savefig("results/training_rewards.png", dpi=300)
plt.show()