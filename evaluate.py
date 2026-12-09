from environment import GridWorld
from agent import QLearningAgent
import numpy as np

env = GridWorld()
agent = QLearningAgent(env)


agent.q_table = np.load("q_table.npy")
agent.epsilon = 0

num_episodes = 100
rewards = []
steps_per_episode = []
successes = []

for episode in range(num_episodes):

    state = env.reset()

    episode_reward = 0
    steps = 0

    for step in range(env.max_steps):

        action = agent.choose_action(state)

        next_state, reward, terminated, truncated = env.step(action)

        episode_reward += reward
        steps += 1

        state = next_state

        if terminated or truncated:
            break

    if terminated:
        steps_per_episode.append(steps)
    rewards.append(episode_reward)
    successes.append(1 if terminated else 0)

print("Evaluation Results")
print("------------------")

print("Success Rate:", np.mean(successes) * 100, "%")
print("Average Reward:", np.mean(rewards))
print("Average Steps:", np.mean(steps_per_episode))