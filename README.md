# RL City Courier – Double Q-Learning Agent

## 1. Project Overview

This project simulates the behavior of a courier in an urban environment with the goal of **optimizing the delivery route** using **Reinforcement Learning (RL)**.  
The agent learns to navigate a grid-based city, avoid obstacles and traffic, and deliver a package as efficiently as possible.

**Goal:**  
Train an agent that achieves a 100% delivery success rate in the fewest possible steps.

---

## 2. Technologies & Environment

- **CityCourierEnv** – custom environment simulating a city grid map.
- **Double Q-Learning Agent** – Q-Learning variant with separate Q-value estimates to reduce overestimation bias.
- **Python Libraries**:
  - `numpy` – numerical computations
  - `matplotlib` – plotting reward and episode length graphs
  - `random` – random action selection
  - `os` – file handling for saving plots
- **Output Graphs** – stored in the `assets/` directory
- **Environment Setup**:
  - Grid size: `10x10`
  - Walls (obstacles)
  - Traffic simulation
  - Rewards & penalties for actions

---

## 3. Training Results (v1.2)

**Key Training Parameters:**
- **α (learning rate):** 0.1  
- **γ (discount factor):** 0.95  
- **ε (exploration rate):** 0.9 → decay 0.995 → min 0.05  
- **episodes:** 2000  
- **reward success:** +20  
- **step penalty:** -0.01  
- **traffic penalty:** -1  
- **wall penalty:** -5  

**Training Progress:**
```
[INFO] Starting training…
Ep   50 | avgR=-0.353 | avgLen=243.3 | eps=0.700
Ep  100 | avgR=2.120 | avgLen=250.0 | eps=0.545
...
Ep 1750 | avgR=2.982 | avgLen=219.8 | eps=0.050
Ep 1800 | avgR=4.210 | avgLen=209.0 | eps=0.050
Ep 1850 | avgR=8.987 | avgLen=171.3 | eps=0.050
Ep 1900 | avgR=11.176 | avgLen=142.4 | eps=0.050
Ep 1950 | avgR=14.560 | avgLen=24.0 | eps=0.050
Ep 2000 | avgR=14.115 | avgLen=28.5 | eps=0.050
```

**Final Evaluation:**
```
=== Greedy Evaluation ===
Standard env -> success rate: 100.0% | avg steps: 18.0
Easy env     -> success rate: 100.0% | avg steps: 18.0
```

---

## 4. Additional Notes

- Plots (`assets/rewards_plot.png`, `assets/lengths_plot.png`) visualize the agent’s improvement over time.
- Each training run overwrites the plots – archive results manually or implement timestamped saving.
- **Double Q-Learning** proved more stable and converged faster compared to classic Q-Learning.

---

## 5. Project Structure

```
rl-city-courier/
│
├── assets/                     # Generated training plots
│   ├── rewards_plot.png
│   └── lengths_plot.png
│
├── src/
│   ├── agent_double_q.py        # Double Q-Learning agent implementation
│   ├── environment_city.py      # CityCourierEnv environment definition
│   ├── make_schema.py           # Initialization script (if required)
│   └── train.py                 # Main training script
│
├── .venv/                       # Virtual environment (do not commit to Git)
│
└── README.md                    # Project documentation
```

---

## 6. How to Run

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Linux/macOS
   .venv\Scripts\activate      # Windows
   pip install -r requirements.txt
   ```

2. Start training:
   ```bash
   python -m src.train
   ```

3. After training, plots will be saved in the `assets/` directory.

---

## 7. Possible Improvements

- Save and load the trained model for testing without retraining.
- Add more difficulty levels to the environment.
- Save plots with timestamps to track training history.
