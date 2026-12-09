from environment import GridWorld
import numpy as np
import random

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

env = GridWorld()

num_episodes = 100

rewards = []
successful_steps = []
successes = []

for episode in range(num_episodes):

    state = env.reset()

    episode_reward = 0
    steps = 0
    terminated = False
    truncated = False

    for step in range(env.max_steps):

        # Choose a random action
        action = random.randrange(env.action_space)

        next_state, reward, terminated, truncated = env.step(action)

        episode_reward += reward
        steps += 1
        state = next_state

        if terminated or truncated:
            break

    rewards.append(episode_reward)
    successes.append(1 if terminated else 0)

    if terminated:
        successful_steps.append(steps)

print("Random Agent Evaluation")
print("-----------------------")
print("Evaluation Episodes:", num_episodes)
print("Success Rate:", np.mean(successes) * 100, "%")
print("Average Reward:", np.mean(rewards))

if successful_steps:
    print("Average Steps to Goal:", np.mean(successful_steps))
    print("Successful Episodes:", len(successful_steps))
else:
    print("Average Steps to Goal: No successful episodes")
    print("Successful Episodes: 0")