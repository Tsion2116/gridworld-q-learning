import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from environment import GridWorld
from agent import QLearningAgent
import numpy as np

env = GridWorld()
agent = QLearningAgent(env)


agent.q_table = np.load("q_table.npy")

def action_to_arrow(action):
    arrows = {
        0: "↑",
        1: "↓",
        2: "←",
        3: "→"
    }

    return arrows[action]

def get_policy(agent, env):

    policy = []

    for row in range(env.rows):
        policy_row = []

        for col in range(env.cols):

            state = (row, col)

            if state in env.obstacles:
                policy_row.append("X")

            elif state == env.goal:
                policy_row.append("G")

            elif state == env.start:
                policy_row.append("S")

            else:
                state_index = agent.state_to_index(state)

                best_action = np.argmax(
                    agent.q_table[state_index, :]
                )

                policy_row.append(action_to_arrow(best_action))

        policy.append(policy_row)

    return policy
def plot_policy(policy, env):

    fig, ax = plt.subplots(figsize=(7, 7))

    ax.set_xlim(0, env.cols)
    ax.set_ylim(0, env.rows)

    ax.set_xticks(np.arange(env.cols + 1))
    ax.set_yticks(np.arange(env.rows + 1))

    ax.grid(True)
    ax.set_aspect("equal")

    for row in range(env.rows):
        for col in range(env.cols):

            cell = policy[row][col]

            x = col + 0.5
            y = env.rows - row - 0.5

            if cell == "X":
                ax.add_patch(
                    patches.Rectangle(
                        (col, env.rows - row - 1),
                        1, 1,
                        color="gray"
                    )
                )

            elif cell == "S":
                ax.text(x, y, "S", ha="center", va="center",
                        fontsize=16, color="green")

            elif cell == "G":
                ax.text(x, y, "G", ha="center", va="center",
                        fontsize=16, color="red")

            else:
                ax.text(x, y, cell, ha="center", va="center",
                        fontsize=20)
    plt.savefig("results/learned_policy.png", dpi=300)
    plt.show()

policy = get_policy(agent, env)
plot_policy(policy, env)