# Multi-Robot Swarm Coordination

This repository contains the full implementation for the Soft Computing project:

- **Team 1:** Swarm behavior classification (SVM, MLP, RF, PSO-tuned SVM)
- **Team 2:** Trajectory prediction (LSTM) + Pathfinding optimization (PSO) + Swarm visualization

## 1) Project Structure

```text
.
├─ data/
│  ├─ raw/
│  │  ├─ Swarm Behavior Data/   # Team 1 — UCI dataset (Aligned/Flocking/Grouped.csv)
│  │  └─ trajnet/               # Team 2 — TrajNet++ data (ETH/UCY format)
│  └─ processed/
├─ models/                      # trained model artifacts (.pt, .joblib)
├─ outputs/
│  ├─ figures/                  # plots, animations, comparison charts
│  └─ reports/                  # metrics JSON, prediction CSVs
├─ src/
│  ├─ team1_swarm/              # Team 1 code
│  │  ├─ data_utils.py
│  │  ├─ models.py
│  │  ├─ visualization.py
│  │  ├─ train.py
│  │  └─ eda.py
│  └─ team2_trajectory/         # Team 2 code
│     ├─ lstm_trajectory.py     # LSTM trajectory prediction
│     ├─ pso_pathfinding.py     # PSO path optimization
│     └─ visualize_swarm.py     # 2D swarm animation
├─ REPORT_OUTLINE.md            # Final academic report structure
├─ requirements.txt
└─ README.md
```

## 2) Setup

1. Create and activate a Python environment (recommended Python 3.10+).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## 3) Add Dataset

Place your Team 1 dataset inside `data/raw/`.

For the UCI Swarm Behaviour dataset used in this project, keep the three files under:

`data/raw/Swarm Behavior Data/`

Expected files:
- `Aligned.csv`
- `Flocking.csv`
- `Grouped.csv`

Supported formats:
- `.csv`
- `.arff`
- delimited text files readable by pandas

## 4) Run Exploratory Data Analysis

```bash
python -m src.team1_swarm.eda --data-path "data/raw/Swarm Behavior Data"
```

Generated outputs:
- Per-file summaries in `outputs/reports/eda_summary_*.txt`
- Aggregate summary in `outputs/reports/eda_summary_aggregate.txt`
- Per-file plots in `outputs/figures/` (class distribution and PCA)

## 5) Train Classification Model

### Baseline SVM

```bash
python -m src.team1_swarm.train --data-path "data/raw/Swarm Behavior Data" --model svm
```

### MLP Neural Network

```bash
python -m src.team1_swarm.train --data-path "data/raw/Swarm Behavior Data" --model mlp
```

### Random Forest

```bash
python -m src.team1_swarm.train --data-path "data/raw/Swarm Behavior Data" --model rf
```

### Practical-Time Lightweight PSO (recommended)

```bash
python -m src.team1_swarm.train --data-path "data/raw/Swarm Behavior Data" --model svm --use-pso --pso-particles 4 --pso-iterations 4 --pso-cv 2 --pso-sample-size 4000
```

PSO speed knobs:
- `--pso-particles`: number of particles
- `--pso-iterations`: optimization iterations
- `--pso-cv`: CV folds used by PSO objective
- `--pso-sample-size`: stratified subset size used only during PSO search (`0` disables sampling)

Generated outputs:
- Trained models per behavior file in `models/`
- Metrics JSON per behavior file in `outputs/reports/`
- Aggregate metrics in `outputs/reports/metrics_<experiment>_aggregate.json`
- PSO experiment aggregate file: `outputs/reports/metrics_svm_pso_aggregate.json`
- Confusion matrix and visualization figures in `outputs/figures/`

## 6) Dataset Label Note

In this UCI release, each file is treated as a binary classification task with `Class` labels (`0/1`) for that behavior view. The training and EDA scripts process all files in the folder and generate separate results for each.

## 7) Suggested Team Workflow

- Member A: EDA and preprocessing validation
- Member B: SVM and MLP experiments
- Member C: PSO tuning and optimization experiments
- Member D: Visualization, report integration, and presentation


## 8) Notes

- The loader auto-detects target label column when possible.
- If auto-detection is incorrect, pass `--target-col` in scripts.
- Keep all experiment settings and outputs for final report reproducibility.

---

# Team 2 — Trajectory Prediction & Optimization

## 9) TrajNet++ Dataset Setup

Team 2 uses the TrajNet++ / ETH-UCY pedestrian trajectory dataset.

**Data format** (tab- or space-separated, NO header):
```
frame_id    ped_id    x    y
```

**Option A — Use real ETH/UCY data:**
1. Download from [TrajNet++](https://github.com/vita-epfl/trajnetplusplusdataset)
2. Place raw `.txt` files in `data/raw/trajnet/` (e.g., `biwi_hotel.txt`)

**Option B — Use synthetic data (quick demo):**
The LSTM script can auto-generate synthetic trajectories — no download needed.

## 10) Run LSTM Trajectory Prediction

```bash
# With real TrajNet++ data:
python -m src.team2_trajectory.lstm_trajectory \
    --data-path "data/raw/trajnet/biwi_hotel.txt" \
    --epochs 30 --seq-len 8 --num-agents 5

# With synthetic data (no dataset required):
python -m src.team2_trajectory.lstm_trajectory \
    --use-synthetic --epochs 30 --num-agents 5
```

Generated outputs:
- Model weights in `models/lstm_trajectory_team2.pt`
- Predictions CSV in `outputs/reports/lstm_predictions_team2.csv`
- Wide-format CSV for visualizer in `outputs/reports/predicted_trajectories.csv`
- Metrics JSON in `outputs/reports/lstm_metrics_team2.json`
- Loss curve plot in `outputs/figures/lstm_loss_curve.png`
- Trajectory comparison in `outputs/figures/lstm_trajectory_comparison.png`

## 11) Run PSO Pathfinding

```bash
python -m src.team2_trajectory.pso_pathfinding
python -m src.team2_trajectory.pso_pathfinding --grid-size 30 --particles 40 --iterations 150
```

Generated outputs:
- Grid + path visualization in `outputs/figures/pso_pathfinding.png`
- Metrics JSON in `outputs/reports/pso_metrics_team2.json`
- Best path CSV in `outputs/reports/pso_best_path.csv`

## 12) Run Swarm Visualization

```bash
# Animate LSTM predictions:
python -m src.team2_trajectory.visualize_swarm \
    --csv "outputs/reports/predicted_trajectories.csv"

# Animate with synthetic data:
python -m src.team2_trajectory.visualize_swarm --use-synthetic

# Save as GIF (headless):
python -m src.team2_trajectory.visualize_swarm --use-synthetic --save-gif --no-show
```

## 13) Report Outline

See `REPORT_OUTLINE.md` for the complete final report structure integrating both teams' work.
