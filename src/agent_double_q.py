import numpy as np
import random


class DoubleQLearningAgent:
    def __init__(self, num_actions, grid_size, alpha=0.1, gamma=0.99, epsilon=0.9, epsilon_min=0.05, epsilon_decay=0.995):
        """
        Double Q-learning agent for a discrete grid environment.

        Args:
            num_actions (int): Number of possible actions in the environment.
            grid_size (int): Size of the environment grid (state space = grid_size^2).
            alpha (float): Learning rate.
            gamma (float): Discount factor.
            epsilon (float): Initial exploration rate.
            epsilon_min (float): Minimum exploration rate after decay.
            epsilon_decay (float): Decay rate for epsilon per episode.
        """
        self.num_actions = num_actions
        self.grid_size = grid_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Initialize two Q-tables for Double Q-learning
        state_size = grid_size * grid_size
        self.q_table_a = np.zeros((state_size, num_actions))
        self.q_table_b = np.zeros((state_size, num_actions))

    def state_to_index(self, state):
        """Convert (x, y) position to state index."""
        return state[1] * self.grid_size + state[0]

    def choose_action(self, state):
        """Choose action using epsilon-greedy policy."""
        if random.random() < self.epsilon:
            return random.randint(0, self.num_actions - 1)
        else:
            s = self.state_to_index(state)
            q_values = self.q_table_a[s] + self.q_table_b[s]
            return int(np.argmax(q_values))

    def learn(self, state, action, reward, next_state):
        """Update Q-tables using Double Q-learning update rule."""
        s = self.state_to_index(state)
        s_next = self.state_to_index(next_state)

        if random.random() < 0.5:
            # Update Q-table A
            best_action = np.argmax(self.q_table_a[s_next])
            td_target = reward + self.gamma * self.q_table_b[s_next][best_action]
            self.q_table_a[s][action] += self.alpha * (td_target - self.q_table_a[s][action])
        else:
            # Update Q-table B
            best_action = np.argmax(self.q_table_b[s_next])
            td_target = reward + self.gamma * self.q_table_a[s_next][best_action]
            self.q_table_b[s][action] += self.alpha * (td_target - self.q_table_b[s][action])

    def decay_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
