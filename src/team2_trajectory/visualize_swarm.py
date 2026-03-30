"""
Team 2 — 2D Swarm Animation with Trajectory Trails
====================================================
Reads predicted trajectory data (CSV) and animates robot/agent movement
on a scatter plot using matplotlib.animation.FuncAnimation.

Each robot gets a distinct colour and leaves a fading trail of its past
positions.

Run (from project root):
    python -m src.team2_trajectory.visualize_swarm \
        --csv "outputs/reports/predicted_trajectories.csv"

    # Or generate a quick demo animation with synthetic data:
    python -m src.team2_trajectory.visualize_swarm --use-synthetic
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================================
#  1.  DATA LOADING
# =====================================================================

def load_wide_csv(csv_path: str | Path, num_robots: int = 5) -> np.ndarray:
    """
    Load the wide-format CSV produced by the LSTM prediction script.

    Expected columns:
        timestep, robot1_x, robot1_y, robot2_x, robot2_y, …

    Returns
    -------
    positions : np.ndarray of shape (T, num_robots, 2)
    """
    df = pd.read_csv(csv_path)
    T = len(df)

    positions = np.zeros((T, num_robots, 2), dtype=np.float32)
    for r in range(num_robots):
        xcol = f"robot{r+1}_x"
        ycol = f"robot{r+1}_y"
        if xcol in df.columns and ycol in df.columns:
            positions[:, r, 0] = df[xcol].values
            positions[:, r, 1] = df[ycol].values
        else:
            print(f"[WARN] Columns {xcol}/{ycol} not found — "
                  f"robot {r+1} will stay at origin.")

    print(f"[VIS] Loaded {T} time-steps for {num_robots} robots.")
    return positions


def generate_synthetic_positions(
    num_robots: int = 5, num_steps: int = 200, seed: int = 42,
) -> np.ndarray:
    """Generate smooth synthetic trajectories for demo purposes."""
    rng = np.random.RandomState(seed)
    positions = np.zeros((num_steps, num_robots, 2), dtype=np.float32)

    for r in range(num_robots):
        x, y = rng.uniform(-5, 5), rng.uniform(-5, 5)
        angle = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(0.2, 0.5)

        for t in range(num_steps):
            positions[t, r, 0] = x
            positions[t, r, 1] = y
            angle += rng.normal(0, 0.08)
            speed = np.clip(speed + rng.normal(0, 0.01), 0.05, 0.6)
            x += speed * math.cos(angle) + rng.normal(0, 0.01)
            y += speed * math.sin(angle) + rng.normal(0, 0.01)

    return positions


# =====================================================================
#  2.  ANIMATION
# =====================================================================

def animate_swarm(
    positions: np.ndarray,
    num_robots: int = 5,
    trail_length: int = 30,
    output_path: Path | None = None,
    show: bool = True,
) -> None:
    """
    Animate multi-robot movement with trajectory trails.

    Parameters
    ----------
    positions    : (T, num_robots, 2)
    trail_length : how many past positions to show as fading trail
    output_path  : save animation as .gif or .mp4
    show         : display the animation window
    """
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation

    T = positions.shape[0]

    # ── Colour palette ───────────────────────────────────────────────
    ROBOT_COLORS = [
        "#e63946",  # red
        "#457b9d",  # steel blue
        "#2a9d8f",  # teal
        "#e9c46a",  # gold
        "#f4a261",  # sandy brown
        "#264653",  # dark teal
        "#a8dadc",  # light blue
        "#d62828",  # crimson
        "#023e8a",  # navy
        "#9b5de5",  # purple
    ]

    # Robot display names
    robot_names = [f"Robot {i+1}" for i in range(num_robots)]

    # ── Figure setup ─────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_facecolor("#1a1a2e")
    fig.patch.set_facecolor("#16213e")

    # Axis limits (with padding)
    x_all = positions[:, :, 0].flatten()
    y_all = positions[:, :, 1].flatten()
    pad = 2.0
    ax.set_xlim(x_all.min() - pad, x_all.max() + pad)
    ax.set_ylim(y_all.min() - pad, y_all.max() + pad)
    ax.set_aspect("equal")
    ax.grid(True, alpha=0.15, color="white")
    ax.set_title("Multi-Robot Swarm Simulation",
                 fontsize=16, fontweight="bold", color="white", pad=12)
    ax.set_xlabel("X Position", color="white", fontsize=11)
    ax.set_ylabel("Y Position", color="white", fontsize=11)
    ax.tick_params(colors="white")
    for spine in ax.spines.values():
        spine.set_color("#333355")

    # ── Create plot elements ─────────────────────────────────────────
    # Current position markers
    scatters = []
    for r in range(num_robots):
        sc = ax.scatter([], [], s=120, color=ROBOT_COLORS[r % len(ROBOT_COLORS)],
                        edgecolors="white", linewidths=0.8, zorder=5,
                        label=robot_names[r])
        scatters.append(sc)

    # Trail lines (one per robot)
    trail_lines = []
    for r in range(num_robots):
        line, = ax.plot([], [], "-", color=ROBOT_COLORS[r % len(ROBOT_COLORS)],
                        alpha=0.4, linewidth=1.5, zorder=3)
        trail_lines.append(line)

    ax.legend(loc="upper right", fontsize=8, facecolor="#1a1a2e",
              edgecolor="#555588", labelcolor="white", framealpha=0.8)

    time_text = ax.text(0.02, 0.95, "", transform=ax.transAxes,
                        fontsize=11, color="#dddddd", fontfamily="monospace")

    # ── Animation functions ──────────────────────────────────────────
    def init():
        for sc in scatters:
            sc.set_offsets(np.empty((0, 2)))
        for line in trail_lines:
            line.set_data([], [])
        time_text.set_text("")
        return scatters + trail_lines + [time_text]

    def update(frame):
        for r in range(num_robots):
            # Current position
            scatters[r].set_offsets([positions[frame, r]])

            # Trail: past `trail_length` positions with fading alpha
            start = max(0, frame - trail_length)
            trail_x = positions[start:frame + 1, r, 0]
            trail_y = positions[start:frame + 1, r, 1]
            trail_lines[r].set_data(trail_x, trail_y)

        time_text.set_text(f"t = {frame:4d} / {T - 1}")
        return scatters + trail_lines + [time_text]

    anim = animation.FuncAnimation(
        fig, update, init_func=init,
        frames=T, interval=50, blit=True,
    )

    # ── Save ─────────────────────────────────────────────────────────
    if output_path:
        suffix = output_path.suffix.lower()
        if suffix == ".gif":
            anim.save(str(output_path), writer="pillow", fps=20, dpi=100)
        elif suffix == ".mp4":
            anim.save(str(output_path), writer="ffmpeg", fps=20, dpi=100)
        else:
            # Default: save as gif
            output_path = output_path.with_suffix(".gif")
            anim.save(str(output_path), writer="pillow", fps=20, dpi=100)
        print(f"[VIS] Animation saved → {output_path}")

    # Save a static snapshot of the final frame
    update(T - 1)
    snapshot_path = FIGURE_DIR / "swarm_final_frame.png"
    fig.savefig(snapshot_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"[VIS] Final-frame snapshot saved → {snapshot_path}")

    if show:
        plt.show()
    plt.close(fig)


# =====================================================================
#  3.  MAIN
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Team 2 — 2D Swarm Trajectory Animation"
    )
    parser.add_argument(
        "--csv", type=str, default=None,
        help="Path to wide-format CSV with robot1_x, robot1_y, … columns.",
    )
    parser.add_argument("--use-synthetic", action="store_true",
                        help="Generate synthetic data for demo.")
    parser.add_argument("--num-robots", type=int, default=5)
    parser.add_argument("--trail-length", type=int, default=30,
                        help="Number of past steps to show as trail.")
    parser.add_argument("--no-show", action="store_true",
                        help="Don't display the animation window.")
    parser.add_argument("--save-gif", action="store_true",
                        help="Save animation as a GIF.")
    args = parser.parse_args()

    if args.csv and Path(args.csv).exists():
        positions = load_wide_csv(args.csv, args.num_robots)
    else:
        if args.csv and not Path(args.csv).exists():
            print(f"[WARN] CSV not found: {args.csv}  → using synthetic data.")
        positions = generate_synthetic_positions(args.num_robots)

    output_path = FIGURE_DIR / "swarm_animation.gif" if args.save_gif else None

    animate_swarm(
        positions,
        num_robots=args.num_robots,
        trail_length=args.trail_length,
        output_path=output_path,
        show=not args.no_show,
    )

    print("\n✓ Visualization complete.")


if __name__ == "__main__":
    main()
