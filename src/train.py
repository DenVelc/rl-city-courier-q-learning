from src.agent_double_q import DoubleQLearningAgent
from src.environment_city import CityCourierEnv
import matplotlib.pyplot as plt
import numpy as np
import os

def train_agent(episodes=2000):
    env = CityCourierEnv(width=10, height=10)

    agent = DoubleQLearningAgent(
        num_actions=4,
        grid_size=10,
        alpha=0.1,
        gamma=0.99,
        epsilon=0.9,
        epsilon_min=0.05,
        epsilon_decay=0.995,
    )

    rewards = []
    lengths = []

    print("[INFO] Starting training…")
    for ep in range(1, episodes + 1):
        state = env.reset()
        total_reward = 0.0
        steps = 0

        while True:
            action = agent.choose_action(state)
            next_state, reward, done = env.step(action)     # <-- 3 návratové hodnoty
            agent.learn(state, action, reward, next_state)
            state = next_state
            total_reward += reward
            steps += 1
            if done:
                break

        agent.decay_epsilon()  # <-- nezapomeň decaovat

        rewards.append(total_reward)
        lengths.append(steps)

        if ep % 50 == 0:
            avgR = np.mean(rewards[-50:])
            avgLen = np.mean(lengths[-50:])
            print(f"Ep {ep:4d} | avgR={avgR:.3f} | avgLen={avgLen:.1f} | eps={agent.epsilon:.3f}")

    return rewards, lengths, agent, env

def evaluate(env, agent, episodes=20, max_steps=250):
    saved_eps = agent.epsilon
    agent.epsilon = 0.0
    successes = 0
    steps_list = []

    for _ in range(episodes):
        state = env.reset()
        for step in range(max_steps):
            action = agent.choose_action(state)
            state, reward, done = env.step(action)          # <-- 3 návratové hodnoty
            if done:
                if reward > 0:  # doručení dává kladný bonus
                    successes += 1
                    steps_list.append(step + 1)
                else:
                    steps_list.append(max_steps)
                break
        else:
            steps_list.append(max_steps)

    agent.epsilon = saved_eps
    rate = 100.0 * successes / episodes
    avg_steps = float(np.mean(steps_list)) if steps_list else float("nan")
    return rate, avg_steps

def main():
    rewards, lengths, agent, _ = train_agent(episodes=2000)

    print("\n=== Greedy Evaluation ===")
    sr_std, st_std = evaluate(CityCourierEnv(width=10, height=10), agent)
    print(f"Standard env -> success rate: {sr_std:.1f}% | avg steps: {st_std:.1f}")

    sr_easy, st_easy = evaluate(CityCourierEnv(width=10, height=10, walls=[], traffic_prob=0.0), agent)
    print(f"Easy env     -> success rate: {sr_easy:.1f}% | avg steps: {st_easy:.1f}")

    os.makedirs("assets", exist_ok=True)
    plt.figure(figsize=(10,4))
    plt.plot(rewards, alpha=0.6)
    plt.title("Episode Rewards")
    plt.xlabel("Episode"); plt.ylabel("Reward"); plt.tight_layout()
    plt.savefig("assets/training_results.png"); plt.close()

    plt.figure(figsize=(10,4))
    plt.plot(lengths, alpha=0.6)
    plt.title("Episode Lengths")
    plt.xlabel("Episode"); plt.ylabel("Steps"); plt.tight_layout()
    plt.savefig("assets/training_lengths.png"); plt.close()

    print("[INFO] Training finished. Plots saved in assets/")

if __name__ == "__main__":
    main()
