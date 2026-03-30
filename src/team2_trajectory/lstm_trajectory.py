"""
Team 2 — LSTM-based Trajectory Prediction
==========================================
Uses trajectory data in TrajNet++ format (ETH/UCY pedestrian datasets)
to train an LSTM that predicts future (x, y) positions of agents given
a sliding window of their past positions.

Dataset:
  TrajNet++ (https://github.com/vita-epfl/trajnetplusplusdataset)
  Raw format:  tab-/space-separated columns —  frame_id  ped_id  x  y
  The ETH (biwi), UCY (crowds/zara/univ) datasets all use this format.

  If no real dataset is available, the script can generate synthetic
  multi-agent trajectory data for demonstration purposes.

Soft-Computing relevance:
  • Recurrent Neural Networks (LSTM) are a core neural-network technique
    covered in Soft Computing syllabi.
  • The model learns temporal dependencies in swarm/agent movement —
    exactly the kind of time-series forecasting problem LSTMs excel at.

Run (from project root):
    # With real TrajNet++ data (e.g. ETH-hotel, biwi_hotel.txt):
    python -m src.team2_trajectory.lstm_trajectory \
        --data-path "data/raw/trajnet/biwi_hotel.txt" \
        --epochs 30 --seq-len 8 --pred-len 12 --num-agents 5

    # With auto-generated synthetic data (for quick demo):
    python -m src.team2_trajectory.lstm_trajectory \
        --use-synthetic --num-agents 5 --epochs 30
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# ── PyTorch imports ──────────────────────────────────────────────────────
try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
except ImportError:
    sys.exit(
        "PyTorch is required.  Install it with:\n"
        "  pip install torch torchvision torchaudio --index-url "
        "https://download.pytorch.org/whl/cpu"
    )

# ── Paths ────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "trajnet"

for d in (MODEL_DIR, REPORT_DIR, FIGURE_DIR, DATA_DIR):
    d.mkdir(parents=True, exist_ok=True)


# =====================================================================
#  1.  DATA LOADING — TrajNet++ / ETH-UCY Format
# =====================================================================

def load_trajnet_data(
    filepath: str | Path, num_agents: int = 5
) -> Dict[int, np.ndarray]:
    """
    Load trajectory data in the standard TrajNet++ / ETH-UCY format.

    Expected file format (tab- or space-separated, NO header):
        frame_id    pedestrian_id    x    y

    This is the format used by:
      • ETH (biwi_eth.txt, biwi_hotel.txt)
      • UCY (crowds_zara01.txt, crowds_zara02.txt, uni_examples.txt)
      • TrajNet++ raw outputs

    Parameters
    ----------
    filepath   : path to the .txt data file
    num_agents : how many unique agents (with longest tracks) to select

    Returns
    -------
    agent_trajectories : dict mapping agent_id → np.ndarray of shape (T_i, 2)
                         where each row is [x, y] at successive frames.
    """
    print(f"[DATA] Loading TrajNet++ file: {filepath}")

    # Auto-detect separator (tab or space)
    df = pd.read_csv(
        filepath, sep=r"\s+", header=None,
        names=["frame", "ped_id", "x", "y"],
        dtype={"frame": float, "ped_id": float, "x": float, "y": float},
    )
    df["frame"] = df["frame"].astype(int)
    df["ped_id"] = df["ped_id"].astype(int)
    df = df.sort_values(["ped_id", "frame"]).reset_index(drop=True)

    print(f"[DATA] Loaded {len(df)} rows  |  "
          f"{df['ped_id'].nunique()} unique agents  |  "
          f"frames {df['frame'].min()}–{df['frame'].max()}")

    # Select the `num_agents` agents with the longest trajectories
    track_lengths = df.groupby("ped_id").size().sort_values(ascending=False)
    selected_ids = track_lengths.head(num_agents).index.tolist()

    agent_trajs: Dict[int, np.ndarray] = {}
    for pid in selected_ids:
        sub = df[df["ped_id"] == pid][["x", "y"]].values.astype(np.float32)
        agent_trajs[pid] = sub

    print(f"[DATA] Selected {len(agent_trajs)} agents "
          f"(track lengths: {[len(v) for v in agent_trajs.values()]})")
    return agent_trajs


# =====================================================================
#  1b.  SYNTHETIC DATA GENERATOR (fallback / demo)
# =====================================================================

def generate_synthetic_data(
    num_agents: int = 5, num_steps: int = 500, seed: int = 42
) -> Dict[int, np.ndarray]:
    """
    Generate synthetic multi-agent trajectories for demonstration.

    Each agent follows a smooth path with random curvature, speed
    variation, and slight noise — mimicking pedestrian or robot motion.

    The generated data is also saved to data/raw/trajnet/synthetic.txt
    in standard TrajNet++ format so it can be reloaded.
    """
    rng = np.random.RandomState(seed)
    agent_trajs: Dict[int, np.ndarray] = {}

    rows = []  # for saving to file
    for agent_id in range(1, num_agents + 1):
        # Random initial position
        x, y = rng.uniform(-5, 5), rng.uniform(-5, 5)
        # Random velocity direction
        angle = rng.uniform(0, 2 * math.pi)
        speed = rng.uniform(0.3, 0.8)
        vx, vy = speed * math.cos(angle), speed * math.sin(angle)

        positions = []
        for t in range(num_steps):
            positions.append([x, y])
            rows.append([t, agent_id, round(x, 4), round(y, 4)])

            # Add curvature and noise to make trajectories realistic
            angle += rng.normal(0, 0.05)          # gradual direction change
            speed = np.clip(speed + rng.normal(0, 0.02), 0.1, 1.0)
            vx = speed * math.cos(angle)
            vy = speed * math.sin(angle)
            x += vx + rng.normal(0, 0.02)         # small position noise
            y += vy + rng.normal(0, 0.02)

        agent_trajs[agent_id] = np.array(positions, dtype=np.float32)

    # Save synthetic data in TrajNet++ format
    syn_path = DATA_DIR / "synthetic.txt"
    syn_df = pd.DataFrame(rows, columns=["frame", "ped_id", "x", "y"])
    syn_df.to_csv(syn_path, sep="\t", header=False, index=False)
    print(f"[DATA] Generated synthetic data → {syn_path}")
    print(f"[DATA] {num_agents} agents × {num_steps} steps")

    return agent_trajs


# =====================================================================
#  2.  PRE-PROCESSING & SLIDING-WINDOW SEQUENCES
# =====================================================================

def normalize_trajectories(
    agent_trajs: Dict[int, np.ndarray],
) -> Tuple[Dict[int, np.ndarray], float, float, float, float]:
    """
    Min-max normalise all trajectories to [0, 1] jointly.

    Returns normalised trajectories and (x_min, x_range, y_min, y_range)
    for inverse transform.
    """
    all_xy = np.concatenate(list(agent_trajs.values()), axis=0)
    x_min, y_min = all_xy[:, 0].min(), all_xy[:, 1].min()
    x_max, y_max = all_xy[:, 0].max(), all_xy[:, 1].max()
    x_range = max(x_max - x_min, 1e-6)
    y_range = max(y_max - y_min, 1e-6)

    normed = {}
    for pid, traj in agent_trajs.items():
        t = traj.copy()
        t[:, 0] = (t[:, 0] - x_min) / x_range
        t[:, 1] = (t[:, 1] - y_min) / y_range
        normed[pid] = t

    return normed, x_min, x_range, y_min, y_range


def create_sequences(
    agent_trajs: Dict[int, np.ndarray],
    seq_len: int,
    pred_len: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build supervised-learning samples using a sliding window over each
    agent's trajectory independently.

    ┌──────────────────────────────┐
    │  Input window (seq_len=8)    │  → Target (pred_len time-steps)
    │  t0  t1  t2  … t7           │     t8 (or t8..t19 if pred_len=12)
    └──────────────────────────────┘

    For simplicity we predict only the NEXT single step (pred_len=1
    by default).  Each sample covers ONE agent at a time.

    Parameters
    ----------
    agent_trajs : dict of agent_id → (T_i, 2) arrays
    seq_len     : number of past time-steps in each input window
    pred_len    : number of future time-steps to predict

    Returns
    -------
    X : (N, seq_len, 2)  — past positions
    Y : (N, 2)           — next position (if pred_len==1)
        or (N, pred_len*2) if pred_len > 1

    The LSTM expects input shape (batch, seq_len, features).
    Each time-step has 2 features: [x, y].
    """
    X_list, Y_list = [], []

    for pid, traj in agent_trajs.items():
        T = traj.shape[0]
        for t in range(T - seq_len - pred_len + 1):
            X_list.append(traj[t : t + seq_len])              # (seq_len, 2)
            if pred_len == 1:
                Y_list.append(traj[t + seq_len])               # (2,)
            else:
                Y_list.append(traj[t + seq_len : t + seq_len + pred_len].flatten())

    X = np.array(X_list, dtype=np.float32)
    Y = np.array(Y_list, dtype=np.float32)
    print(f"[SEQ]  Created {X.shape[0]} sequences  "
          f"(seq_len={seq_len}, pred_len={pred_len}, features=2)")
    return X, Y


# =====================================================================
#  3.  LSTM MODEL DEFINITION
# =====================================================================

class TrajectoryLSTM(nn.Module):
    """
    A stacked-LSTM regressor for next-step trajectory prediction.

    Architecture
    ------------
    Input  →  LSTM (2 layers, hidden_size=128)  →  FC  →  Output

    • Input features  = 2  (x, y per time-step)
    • Output features = 2  (predicted next x, y)
    • We use the hidden state from the *last* time-step of the
      sequence to make the prediction (many-to-one).
    """

    def __init__(self, input_size: int = 2, hidden_size: int = 128,
                 num_layers: int = 2, output_size: int = 2):
        super().__init__()

        # ── LSTM backbone ────────────────────────────────────────────
        # batch_first=True  →  input shape is (batch, seq_len, features)
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2,
        )

        # ── Fully-connected head ─────────────────────────────────────
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, seq_len, input_size)

        Returns
        -------
        pred : (batch, output_size)   — predicted next (x, y)
        """
        # lstm_out shape: (batch, seq_len, hidden_size)
        lstm_out, (h_n, c_n) = self.lstm(x)

        # Take the output of the LAST time-step (many-to-one mapping).
        # This captures the full temporal context of the input window.
        last_hidden = lstm_out[:, -1, :]   # (batch, hidden_size)

        return self.fc(last_hidden)        # (batch, output_size)


# =====================================================================
#  4.  TRAINING LOOP
# =====================================================================

def train_model(
    model: TrajectoryLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 30,
    lr: float = 1e-3,
    device: str = "cpu",
) -> dict:
    """Train the LSTM and return a metrics dictionary."""

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=5, factor=0.5
    )

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        # ── Training phase ───────────────────────────────────────────
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * xb.size(0)

        train_loss = running_loss / len(train_loader.dataset)

        # ── Validation phase ─────────────────────────────────────────
        model.eval()
        val_running = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                pred = model(xb)
                val_running += criterion(pred, yb).item() * xb.size(0)

        val_loss = val_running / len(val_loader.dataset)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  │  "
                  f"train_MSE={train_loss:.6f}  │  val_MSE={val_loss:.6f}")

    return history


# =====================================================================
#  5.  EVALUATION & PREDICTION EXPORT
# =====================================================================

def evaluate_and_export(
    model: TrajectoryLSTM,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    norm_params: Tuple[float, float, float, float],
    device: str = "cpu",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run inference on test set, denormalise predictions, compute ADE/FDE,
    and export CSVs for downstream visualization.
    """
    x_min, x_range, y_min, y_range = norm_params

    model.eval()
    with torch.no_grad():
        preds = model(
            torch.tensor(X_test, dtype=torch.float32).to(device)
        ).cpu().numpy()

    # Denormalise
    def denorm(arr):
        out = arr.copy()
        out[:, 0] = out[:, 0] * x_range + x_min
        out[:, 1] = out[:, 1] * y_range + y_min
        return out

    actuals_dn = denorm(Y_test)
    preds_dn = denorm(preds)

    # Compute ADE (Average Displacement Error) and FDE
    displacements = np.sqrt(np.sum((actuals_dn - preds_dn) ** 2, axis=1))
    ade = float(displacements.mean())
    fde = float(displacements[-1]) if len(displacements) > 0 else 0.0
    print(f"\n  [EVAL] ADE = {ade:.4f}  |  FDE = {fde:.4f}")

    # Build a tidy DataFrame
    tidy_records = []
    for t in range(len(preds_dn)):
        tidy_records.append({
            "timestep": t,
            "actual_x": actuals_dn[t, 0],
            "actual_y": actuals_dn[t, 1],
            "pred_x": preds_dn[t, 0],
            "pred_y": preds_dn[t, 1],
            "displacement": displacements[t],
        })
    tidy_df = pd.DataFrame(tidy_records)

    # Build wide-format CSV for the swarm visualizer (group into 5 robots)
    num_robots = 5
    chunk_size = len(preds_dn) // num_robots
    wide_records = []
    for t in range(chunk_size):
        row = {"timestep": t}
        for r in range(num_robots):
            idx = r * chunk_size + t
            if idx < len(preds_dn):
                row[f"robot{r+1}_x"] = preds_dn[idx, 0]
                row[f"robot{r+1}_y"] = preds_dn[idx, 1]
        wide_records.append(row)
    wide_df = pd.DataFrame(wide_records)

    return tidy_df, wide_df, ade, fde


# =====================================================================
#  6.  PLOTTING
# =====================================================================

def plot_loss_curve(history: dict, save_path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(history["train_loss"], label="Train MSE", linewidth=2)
    ax.plot(history["val_loss"], label="Val MSE", linewidth=2)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE Loss")
    ax.set_title("LSTM Training — Loss Curve")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Loss curve saved → {save_path}")


def plot_trajectory_comparison(
    agent_trajs_orig: Dict[int, np.ndarray],
    X_test: np.ndarray,
    preds_norm: np.ndarray,
    norm_params: Tuple,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    x_min, x_range, y_min, y_range = norm_params

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = plt.cm.tab10.colors

    # Plot original full trajectories (faint)
    for i, (pid, traj) in enumerate(agent_trajs_orig.items()):
        ax.plot(traj[:, 0], traj[:, 1], "-", color=colors[i % 10],
                alpha=0.2, linewidth=1)

    # Plot last few test windows and predictions
    num_show = min(50, len(X_test))
    for t in range(0, num_show, 5):
        # Denorm the input window
        window = X_test[t].copy()
        window[:, 0] = window[:, 0] * x_range + x_min
        window[:, 1] = window[:, 1] * y_range + y_min
        pred_pt = preds_norm[t].copy()
        pred_pt[0] = pred_pt[0] * x_range + x_min
        pred_pt[1] = pred_pt[1] * y_range + y_min

        ax.plot(window[:, 0], window[:, 1], "o-", color="#457b9d",
                alpha=0.3, markersize=2, linewidth=1)
        ax.plot(pred_pt[0], pred_pt[1], "x", color="#e63946",
                markersize=6, markeredgewidth=2)

    ax.set_title("LSTM Trajectory Prediction\n(blue = observed, red × = predicted)",
                 fontsize=13)
    ax.set_xlabel("X position")
    ax.set_ylabel("Y position")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"[PLOT] Trajectory comparison saved → {save_path}")


# =====================================================================
#  7.  MAIN
# =====================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Team 2 — LSTM Trajectory Prediction (TrajNet++ format)"
    )
    parser.add_argument(
        "--data-path", type=str, default=None,
        help="Path to a TrajNet++ format data file (.txt). "
             "Columns: frame_id  ped_id  x  y  (tab/space separated).",
    )
    parser.add_argument(
        "--use-synthetic", action="store_true",
        help="Generate and use synthetic trajectory data for demo.",
    )
    parser.add_argument("--num-agents", type=int, default=5,
                        help="Number of agents to model (default 5).")
    parser.add_argument("--seq-len", type=int, default=8,
                        help="LSTM input sequence length (past time-steps). "
                             "TrajNet++ standard is 8 (≈3.2s at 2.5fps).")
    parser.add_argument("--pred-len", type=int, default=1,
                        help="Future steps to predict (1 = next step).")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    # ── Load data ────────────────────────────────────────────────────
    if args.use_synthetic or args.data_path is None:
        if args.data_path is None and not args.use_synthetic:
            print("[INFO] No --data-path provided; generating synthetic data.\n"
                  "       To use real data, pass a TrajNet++ .txt file.\n")
        agent_trajs = generate_synthetic_data(
            num_agents=args.num_agents, num_steps=500
        )
    else:
        agent_trajs = load_trajnet_data(args.data_path, args.num_agents)

    # ── Normalise ────────────────────────────────────────────────────
    normed, x_min, x_range, y_min, y_range = normalize_trajectories(agent_trajs)
    norm_params = (x_min, x_range, y_min, y_range)

    # ── Create sequences ─────────────────────────────────────────────
    X, Y = create_sequences(normed, args.seq_len, args.pred_len)

    if X.shape[0] < 10:
        sys.exit("[ERROR] Not enough data to create sequences. "
                 "Try reducing --seq-len or using more data.")

    # ── Train / Val / Test split (70/15/15) ──────────────────────────
    N = X.shape[0]
    i_train = int(0.70 * N)
    i_val = int(0.85 * N)

    X_train, Y_train = X[:i_train], Y[:i_train]
    X_val, Y_val = X[i_train:i_val], Y[i_train:i_val]
    X_test, Y_test = X[i_val:], Y[i_val:]

    print(f"[SPLIT] Train={X_train.shape[0]}  Val={X_val.shape[0]}  "
          f"Test={X_test.shape[0]}")

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(Y_train))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(Y_val))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)

    # ── Build model ──────────────────────────────────────────────────
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[MODEL] Device: {device}")

    output_size = 2 if args.pred_len == 1 else args.pred_len * 2
    model = TrajectoryLSTM(
        input_size=2,
        hidden_size=args.hidden_size,
        num_layers=2,
        output_size=output_size,
    )
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[MODEL] TrajectoryLSTM — {total_params:,} parameters")

    # ── Train ────────────────────────────────────────────────────────
    history = train_model(model, train_loader, val_loader,
                          epochs=args.epochs, lr=args.lr, device=device)

    # ── Save model ───────────────────────────────────────────────────
    model_path = MODEL_DIR / "lstm_trajectory_team2.pt"
    torch.save(model.state_dict(), model_path)
    print(f"[SAVE] Model weights → {model_path}")

    # ── Evaluate & export predictions ────────────────────────────────
    tidy_df, wide_df, ade, fde = evaluate_and_export(
        model, X_test, Y_test, norm_params, device
    )

    pred_csv = REPORT_DIR / "lstm_predictions_team2.csv"
    tidy_df.to_csv(pred_csv, index=False)
    print(f"[SAVE] Predictions (tidy) → {pred_csv}")

    wide_csv = REPORT_DIR / "predicted_trajectories.csv"
    wide_df.to_csv(wide_csv, index=False)
    print(f"[SAVE] Predictions (wide, for visualizer) → {wide_csv}")

    # ── Save metrics ─────────────────────────────────────────────────
    metrics = {
        "final_train_mse": history["train_loss"][-1],
        "final_val_mse": history["val_loss"][-1],
        "ade": ade,
        "fde": fde,
        "epochs": args.epochs,
        "seq_len": args.seq_len,
        "pred_len": args.pred_len,
        "num_agents": args.num_agents,
        "hidden_size": args.hidden_size,
        "total_params": total_params,
        "dataset": "TrajNet++ (synthetic)" if args.use_synthetic or args.data_path is None
                   else str(args.data_path),
    }
    metrics_path = REPORT_DIR / "lstm_metrics_team2.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[SAVE] Metrics → {metrics_path}")

    # ── Plots ────────────────────────────────────────────────────────
    plot_loss_curve(history, FIGURE_DIR / "lstm_loss_curve.png")

    # Get raw predictions for trajectory plot
    model.eval()
    with torch.no_grad():
        preds_norm = model(
            torch.tensor(X_test, dtype=torch.float32).to(device)
        ).cpu().numpy()

    plot_trajectory_comparison(
        agent_trajs, X_test, preds_norm, norm_params,
        FIGURE_DIR / "lstm_trajectory_comparison.png",
    )

    print("\n✓ Team 2 — LSTM trajectory prediction complete.")


if __name__ == "__main__":
    main()
