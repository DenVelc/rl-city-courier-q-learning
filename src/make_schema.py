
from environment_city import CityCourierEnv
import matplotlib.pyplot as plt
import numpy as np

def draw_env_snapshot(path="assets/env_example.png"):
    env = CityCourierEnv(size=6, num_walls=6, traffic_p=0.12, max_steps=150, seed=7)
    s = env.reset()
    size = env.size
    # Build a simple image: 0=empty, 1=wall, 2=pickup, 3=drop, 4=agent
    grid = np.zeros((size, size))
    for (x,y) in env.walls:
        grid[y,x] = 1
    px, py = env.pickup
    dx, dy = env.drop
    ax, ay, _ = s
    grid[py, px] = 2
    grid[dy, dx] = 3
    grid[ay, ax] = 4

    plt.figure()
    plt.imshow(grid, interpolation="nearest")
    plt.title("CityCourierEnv snapshot")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.gca().invert_yaxis()
    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()

if __name__ == "__main__":
    draw_env_snapshot()
