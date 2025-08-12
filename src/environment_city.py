import numpy as np
import random


class CityCourierEnv:
    def __init__(self, width=10, height=10, walls=None, traffic_prob=0.0):
        self.width = width
        self.height = height
        self.traffic_prob = traffic_prob

        # Pokud nejsou zadány zdi, nastavíme nějaké defaultní
        if walls is None:
            self.walls = [(3, 3), (3, 4), (4, 4)]
        else:
            self.walls = walls

        self.actions = {
            0: (-1, 0),  # nahoru
            1: (1, 0),   # dolů
            2: (0, -1),  # doleva
            3: (0, 1)    # doprava
        }

        self.reset()

    def reset(self):
        self.agent_pos = (0, 0)
        self.package_pos = (self.width - 1, 0)
        self.delivery_pos = (self.width - 1, self.height - 1)
        self.steps = 0
        self.has_package = False

        # dynamická auta (provoz) – vygenerujeme na začátku
        self.traffic = set()
        for x in range(self.width):
            for y in range(self.height):
                if random.random() < self.traffic_prob and (x, y) not in [self.agent_pos, self.package_pos, self.delivery_pos]:
                    self.traffic.add((x, y))

        return self._get_state()

    def _get_state(self):
        # Stav = (x_agenta, y_agenta, má_balíček, x_balíčku, y_balíčku)
        return (
            self.agent_pos[0],
            self.agent_pos[1],
            int(self.has_package),
            self.package_pos[0],
            self.package_pos[1]
        )

    def step(self, action):
        dx, dy = self.actions[action]
        new_x = max(0, min(self.width - 1, self.agent_pos[0] + dx))
        new_y = max(0, min(self.height - 1, self.agent_pos[1] + dy))
        new_pos = (new_x, new_y)

        reward = -0.01
        done = False

        # Náraz do zdi
        if new_pos in self.walls:
            reward -= 1
        # Náraz do auta
        elif new_pos in self.traffic:
            reward -= 2
        else:
            self.agent_pos = new_pos

        # Sebrání balíčku
        if not self.has_package and self.agent_pos == self.package_pos:
            self.has_package = True
            reward += 5

        # Doručení balíčku
        if self.has_package and self.agent_pos == self.delivery_pos:
            reward += 10
            done = True

        self.steps += 1
        if self.steps >= 250:
            done = True

        return self._get_state(), reward, done

    def render(self):
        grid = [["." for _ in range(self.width)] for _ in range(self.height)]

        for wx, wy in self.walls:
            grid[wy][wx] = "#"

        for tx, ty in self.traffic:
            grid[ty][tx] = "T"

        px, py = self.package_pos
        grid[py][px] = "P"

        dx, dy = self.delivery_pos
        grid[dy][dx] = "D"

        ax, ay = self.agent_pos
        grid[ay][ax] = "A"

        for row in grid:
            print(" ".join(row))
        print()
