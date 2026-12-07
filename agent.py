import numpy as np
import random

class QLearningAgent:

    def __init__(self, env):
        self.q_table = np.zeros((env.observation_space, env.action_space))
        self.cols= env.cols
        self.n_actions = env.action_space
        self.alpha = 0.9
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_decay = 0.9995
        self.min_epsilon = 0.01

    def state_to_index(self, state):
        row, col = state
        return row * self.cols + col

    def choose_action(self, state):
        if random.uniform(0, 1) < self.epsilon:
            return random.randrange(self.n_actions)
        else:
            return np.argmax(self.q_table[self.state_to_index(state), :])

    def update(self, state, action, reward, next_state, terminated):
        current_index = self.state_to_index(state)
        next_index = self.state_to_index(next_state)

        current_q = self.q_table[current_index, action]
        
        if terminated:
            future_q = 0
        else:
            future_q = np.max(self.q_table[next_index, :])


        self.q_table[current_index, action] = (1- self.alpha)* current_q + self.alpha*(reward + self.gamma * future_q)

    def decay_epsilon(self):
        self.epsilon = max(
            self.min_epsilon,
            self.epsilon * self.epsilon_decay
        )