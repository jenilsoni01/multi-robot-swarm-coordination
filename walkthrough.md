# Walkthrough — Team 2: Trajectory Prediction, PSO Pathfinding & Visualization

## Summary

Built all four deliverables for the Multi-Robot Swarm Coordination project, creating Team 2's codebase alongside Team 1's existing work:

| # | Deliverable | File | Status |
|---|---|---|---|
| 1 | **LSTM Trajectory Prediction** | [lstm_trajectory.py](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/src/team2_trajectory/lstm_trajectory.py) | ✅ Tested |
| 2 | **PSO Pathfinding** | [pso_pathfinding.py](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/src/team2_trajectory/pso_pathfinding.py) | ✅ Tested |
| 3 | **Swarm Animation** | [visualize_swarm.py](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/src/team2_trajectory/visualize_swarm.py) | ✅ Tested |
| 4 | **Report Outline** | [REPORT_OUTLINE.md](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/REPORT_OUTLINE.md) | ✅ Complete |

---

## Files Created

### Source Code (`src/team2_trajectory/`)

- **`lstm_trajectory.py`** — LSTM neural network for trajectory prediction
  - Supports **TrajNet++ format** (frame_id, ped_id, x, y) from ETH/UCY datasets
  - Also supports auto-generated synthetic data for quick demos
  - 2-layer LSTM → FC head → predicts next (x, y) position
  - Outputs: model weights, predictions CSV, metrics JSON, loss curve + trajectory plots

- **`pso_pathfinding.py`** — Particle Swarm Optimization on a 2D obstacle grid
  - Classic PSO with inertia weight, cognitive & social coefficients
  - Each particle encodes waypoint-based path candidates
  - Fitness = path_length + obstacle_penalty + goal_distance
  - Outputs: grid+path visualization, convergence curve, metrics JSON

- **`visualize_swarm.py`** — Animated 2D scatter plot of multi-robot swarm
  - Dark-themed plot with distinct robot colors and fading trajectory trails
  - Supports reading LSTM predictions CSV or synthetic data
  - Exports GIF animation and static final-frame PNG

### Other Files

- **`REPORT_OUTLINE.md`** — 12-section academic report structure covering both teams
- **`requirements.txt`** — Added `torch>=2.0`
- **`README.md`** — Updated with Team 2 sections (§9–§13: dataset, LSTM, PSO, viz, report)

---

## Generated Outputs

All three scripts were tested successfully. Key results:

### LSTM Trajectory Prediction
- Final train MSE: ~0.002, Val MSE: ~0.0003
- ADE (Average Displacement Error): 0.2082

````carousel
![LSTM Loss Curve](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/outputs/figures/lstm_loss_curve.png)
<!-- slide -->
![LSTM Trajectory Comparison](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/outputs/figures/lstm_trajectory_comparison.png)
````

### PSO Pathfinding
- Best fitness: 26.38 (collision-free path found)
- 0 obstacle collisions
- Clear convergence from ~540 → 26 fitness over 100 iterations

![PSO Pathfinding Results](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/outputs/figures/pso_pathfinding.png)

### Swarm Visualization
- GIF animation saved (1.2MB) with 200 frames at 20fps
- Dark-themed with robot trails

![Swarm Final Frame](file:///d:/.NU/6/SC%20-%203CS109ME24/multi-robot-swarm-coordination/outputs/figures/swarm_final_frame.png)

---

## How to Run

```bash
# 1. LSTM (synthetic data, no download needed)
python -m src.team2_trajectory.lstm_trajectory --use-synthetic --epochs 30

# 1b. LSTM (with real TrajNet++ data)
python -m src.team2_trajectory.lstm_trajectory --data-path "data/raw/trajnet/biwi_hotel.txt"

# 2. PSO Pathfinding
python -m src.team2_trajectory.pso_pathfinding

# 3. Visualization (animated)
python -m src.team2_trajectory.visualize_swarm --use-synthetic --save-gif
```

---

## TrajNet++ Dataset Note

The LSTM script was adapted per user request to use the **TrajNet++ / ETH-UCY** dataset format instead of the UCI Swarm Behaviour data. The expected input is a tab/space-separated `.txt` file with columns:

```
frame_id    ped_id    x    y
```

To get real data, clone [vita-epfl/trajnetplusplusdataset](https://github.com/vita-epfl/trajnetplusplusdataset) and follow their extraction instructions, or simply use `--use-synthetic` for demonstration.
