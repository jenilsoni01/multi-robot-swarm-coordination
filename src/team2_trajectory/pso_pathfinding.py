"""
Team 2 — Particle Swarm Optimization (PSO) for Robot Pathfinding
=================================================================
Implements a classic PSO algorithm to find collision-free paths on a
2D grid from a start point to a target point, navigating around
obstacles.

Soft-Computing relevance:
  • PSO is a swarm-intelligence meta-heuristic directly covered in
    Soft Computing curricula.
  • Each "particle" represents a candidate path; the swarm collectively
    converges on the optimal route.

Run (from project root):
    python -m src.team2_trajectory.pso_pathfinding
    python -m src.team2_trajectory.pso_pathfinding --grid-size 30 --particles 40 --iterations 150
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"

for d in (REPORT_DIR, FIGURE_DIR):
    d.mkdir(parents=True, exist_ok=True)


# =====================================================================
#  1.  GRID ENVIRONMENT
# =====================================================================

class GridEnvironment:
    """
    A 2D grid world with obstacles.

    Cell values:
        0 = free
        1 = obstacle
    """

    def __init__(self, size: int = 20, obstacle_density: float = 0.20,
                 seed: int = 42):
        self.size = size
        rng = np.random.RandomState(seed)
        self.grid = (rng.rand(size, size) < obstacle_density).astype(int)

        # Guarantee start and goal cells are free
        self.start = (1, 1)
        self.goal = (size - 2, size - 2)
        self._clear_around(self.start, radius=1)
        self._clear_around(self.goal, radius=1)

    def _clear_around(self, cell: Tuple[int, int], radius: int = 1):
        r, c = cell
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    self.grid[nr, nc] = 0

    def is_free(self, r: int, c: int) -> bool:
        if 0 <= r < self.size and 0 <= c < self.size:
            return self.grid[r, c] == 0
        return False


# =====================================================================
#  2.  PATH REPRESENTATION
# =====================================================================

def interpolate_waypoints(
    waypoints: np.ndarray, start: Tuple, goal: Tuple, grid_size: int
) -> List[Tuple[int, int]]:
    """
    Convert a particle's continuous waypoints into a discrete grid path.

    Each particle stores `num_waypoints` intermediate (row, col) pairs as
    continuous values.  We prepend the start, append the goal, then
    linearly interpolate between consecutive waypoints to produce a
    step-by-step grid path.
    """
    pts = [(start[0], start[1])]
    for i in range(0, len(waypoints), 2):
        r = int(np.clip(round(waypoints[i]), 0, grid_size - 1))
        c = int(np.clip(round(waypoints[i + 1]), 0, grid_size - 1))
        pts.append((r, c))
    pts.append((goal[0], goal[1]))

    # Bresenham-like linear interpolation between consecutive waypoints
    path: List[Tuple[int, int]] = []
    for idx in range(len(pts) - 1):
        r0, c0 = pts[idx]
        r1, c1 = pts[idx + 1]
        steps = max(abs(r1 - r0), abs(c1 - c0), 1)
        for s in range(steps + 1):
            t = s / steps
            r = int(round(r0 + t * (r1 - r0)))
            c = int(round(c0 + t * (c1 - c0)))
            if not path or (r, c) != path[-1]:
                path.append((r, c))

    return path


# =====================================================================
#  3.  FITNESS FUNCTION
# =====================================================================

def path_fitness(
    waypoints: np.ndarray, env: GridEnvironment
) -> float:
    """
    Evaluate a candidate path.

    Fitness = path_length + heavy_penalty * obstacle_collisions

    Lower is better.
    """
    path = interpolate_waypoints(
        waypoints, env.start, env.goal, env.size
    )

    length = 0.0
    collisions = 0
    for i, (r, c) in enumerate(path):
        if not env.is_free(r, c):
            collisions += 1
        if i > 0:
            dr = r - path[i - 1][0]
            dc = c - path[i - 1][1]
            length += math.sqrt(dr * dr + dc * dc)

    # Euclidean distance from last waypoint to goal (penalises paths
    # that don't actually reach the target)
    dist_to_goal = math.sqrt(
        (path[-1][0] - env.goal[0]) ** 2 +
        (path[-1][1] - env.goal[1]) ** 2
    )

    OBSTACLE_PENALTY = 100.0
    GOAL_PENALTY = 50.0

    fitness = length + OBSTACLE_PENALTY * collisions + GOAL_PENALTY * dist_to_goal
    return fitness


# =====================================================================
#  4.  PSO ALGORITHM
# =====================================================================

class ParticleSwarmOptimizer:
    """
    Standard PSO with inertia weight for path optimization.

    Each particle's position encodes `num_waypoints` intermediate
    (row, col) waypoint pairs as a flat vector of length 2*num_waypoints.
    """

    def __init__(
        self,
        env: GridEnvironment,
        num_particles: int = 30,
        num_waypoints: int = 4,
        max_iterations: int = 100,
        w: float = 0.7,     # inertia weight
        c1: float = 1.5,    # cognitive (personal best) coefficient
        c2: float = 1.5,    # social (global best) coefficient
        seed: int = 42,
    ):
        self.env = env
        self.num_particles = num_particles
        self.dim = num_waypoints * 2           # each waypoint = (r, c)
        self.max_iter = max_iterations
        self.w, self.c1, self.c2 = w, c1, c2
        random.seed(seed)
        np.random.seed(seed)

        # Initialise positions randomly inside the grid
        self.positions = np.random.uniform(
            0, env.size - 1, (num_particles, self.dim)
        )
        self.velocities = np.random.uniform(
            -1, 1, (num_particles, self.dim)
        )

        # Personal bests
        self.pbest_pos = self.positions.copy()
        self.pbest_fit = np.array([
            path_fitness(p, env) for p in self.positions
        ])

        # Global best
        best_idx = self.pbest_fit.argmin()
        self.gbest_pos = self.pbest_pos[best_idx].copy()
        self.gbest_fit = self.pbest_fit[best_idx]

        self.history: List[float] = [self.gbest_fit]

    def optimize(self) -> dict:
        """Run PSO iterations and return results."""
        print(f"\n{'='*60}")
        print(f"  PSO Pathfinding  |  particles={self.num_particles}  "
              f"iter={self.max_iter}  waypoints={self.dim // 2}")
        print(f"  Start={self.env.start}  Goal={self.env.goal}  "
              f"Grid={self.env.size}×{self.env.size}")
        print(f"{'='*60}")

        for iteration in range(1, self.max_iter + 1):
            for i in range(self.num_particles):
                r1 = np.random.rand(self.dim)
                r2 = np.random.rand(self.dim)

                # ── PSO velocity update ──────────────────────────────
                #   v = w·v  +  c1·r1·(pbest - x)  +  c2·r2·(gbest - x)
                self.velocities[i] = (
                    self.w * self.velocities[i]
                    + self.c1 * r1 * (self.pbest_pos[i] - self.positions[i])
                    + self.c2 * r2 * (self.gbest_pos - self.positions[i])
                )

                # ── Position update ──────────────────────────────────
                self.positions[i] += self.velocities[i]

                # Clamp to grid bounds
                self.positions[i] = np.clip(
                    self.positions[i], 0, self.env.size - 1
                )

                # ── Evaluate fitness ─────────────────────────────────
                fit = path_fitness(self.positions[i], self.env)

                if fit < self.pbest_fit[i]:
                    self.pbest_fit[i] = fit
                    self.pbest_pos[i] = self.positions[i].copy()

                if fit < self.gbest_fit:
                    self.gbest_fit = fit
                    self.gbest_pos = self.positions[i].copy()

            self.history.append(self.gbest_fit)

            if iteration % 20 == 0 or iteration == 1:
                print(f"  iter {iteration:4d}  │  best_fitness = "
                      f"{self.gbest_fit:.4f}")

        best_path = interpolate_waypoints(
            self.gbest_pos, self.env.start, self.env.goal, self.env.size
        )
        collisions = sum(
            1 for r, c in best_path if not self.env.is_free(r, c)
        )

        results = {
            "best_fitness": float(self.gbest_fit),
            "path_length": len(best_path),
            "collisions": collisions,
            "iterations": self.max_iter,
            "particles": self.num_particles,
            "best_path": best_path,
            "convergence": self.history,
        }
        print(f"\n  ✓ Best fitness = {self.gbest_fit:.4f}  |  "
              f"Path length = {len(best_path)} steps  |  "
              f"Collisions = {collisions}")
        return results


# =====================================================================
#  5.  VISUALIZATION
# =====================================================================

def plot_results(env: GridEnvironment, results: dict) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # ── Left: Grid + Best Path ───────────────────────────────────────
    ax = axes[0]
    # Custom colormap: free=white, obstacle=dark grey
    cmap = mcolors.ListedColormap(["#f0f0f0", "#3a3a3a"])
    ax.imshow(env.grid, cmap=cmap, origin="upper")

    path = results["best_path"]
    rows = [p[0] for p in path]
    cols = [p[1] for p in path]
    ax.plot(cols, rows, "o-", color="#e63946", markersize=3,
            linewidth=2, label="PSO Path")
    ax.plot(env.start[1], env.start[0], "s", color="#2a9d8f",
            markersize=12, label="Start", zorder=5)
    ax.plot(env.goal[1], env.goal[0], "*", color="#e9c46a",
            markersize=16, label="Goal", zorder=5)
    ax.set_title("PSO Optimal Path on Grid", fontsize=13)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_xlabel("Column")
    ax.set_ylabel("Row")

    # ── Right: Convergence Curve ─────────────────────────────────────
    ax2 = axes[1]
    ax2.plot(results["convergence"], linewidth=2, color="#264653")
    ax2.set_xlabel("Iteration")
    ax2.set_ylabel("Best Fitness")
    ax2.set_title("PSO Convergence Curve", fontsize=13)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Particle Swarm Optimization — Pathfinding", fontsize=15,
                 fontweight="bold")
    fig.tight_layout()
    save_path = FIGURE_DIR / "pso_pathfinding.png"
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] PSO results saved → {save_path}")


# =====================================================================
#  6.  MAIN
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Team 2 — PSO Pathfinding on 2D Grid"
    )
    parser.add_argument("--grid-size", type=int, default=20)
    parser.add_argument("--obstacle-density", type=float, default=0.20)
    parser.add_argument("--particles", type=int, default=30)
    parser.add_argument("--waypoints", type=int, default=4,
                        help="Intermediate waypoints per path candidate.")
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = GridEnvironment(
        size=args.grid_size,
        obstacle_density=args.obstacle_density,
        seed=args.seed,
    )

    pso = ParticleSwarmOptimizer(
        env=env,
        num_particles=args.particles,
        num_waypoints=args.waypoints,
        max_iterations=args.iterations,
        seed=args.seed,
    )

    results = pso.optimize()

    # Save metrics (omit the full path list for JSON)
    metrics = {k: v for k, v in results.items()
               if k not in ("best_path", "convergence")}
    metrics["convergence_start"] = results["convergence"][0]
    metrics["convergence_end"] = results["convergence"][-1]
    metrics_path = REPORT_DIR / "pso_metrics_team2.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SAVE] Metrics → {metrics_path}")

    # Save the path as CSV for the animator
    import pandas as pd
    path_df = pd.DataFrame(results["best_path"], columns=["row", "col"])
    path_csv = REPORT_DIR / "pso_best_path.csv"
    path_df.to_csv(path_csv, index=False)
    print(f"[SAVE] Best path → {path_csv}")

    plot_results(env, results)
    print("\n✓ Team 2 — PSO pathfinding complete.")


if __name__ == "__main__":
    main()
