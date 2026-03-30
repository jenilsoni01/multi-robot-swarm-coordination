# Multi-Robot Swarm Coordination — Final Report Outline
## Soft Computing (3CS109ME24) — Academic Report Structure

---

## 1. Title Page
- **Title:** Multi-Robot Swarm Coordination Using Soft Computing Techniques
- **Course:** Soft Computing (3CS109ME24)
- **Team Members:** [Names and enrollment numbers]
- **Date:** [Submission date]
- **Institution:** Nirma University, CSE Department

---

## 2. Abstract (200-250 words)
- Brief overview of the problem: coordinating multiple autonomous robots
- Two-pronged approach: classification (Team 1) + prediction & optimization (Team 2)
- Key techniques: SVM, MLP Neural Network, LSTM, Particle Swarm Optimization
- Summary of results: classification accuracy, trajectory prediction ADE/FDE, PSO convergence

---

## 3. Introduction

### 3.1 Problem Statement
- Define multi-robot swarm coordination and its real-world applications
- Why predicting and classifying swarm behaviour is important (disaster response, warehouse robots, drone fleets)

### 3.2 Objectives
1. Classify collective swarm behaviour states (Flocking, Aligned, Grouped) using ML/NN
2. Predict future agent trajectories using LSTM neural networks
3. Optimize robot pathfinding using Particle Swarm Optimization
4. Visualize and simulate swarm dynamics

### 3.3 Scope of Work
- Team 1: Behaviour classification (SVM, MLP, RF, PSO-tuned SVM)
- Team 2: Trajectory prediction (LSTM) + Pathfinding optimization (PSO) + Visualization

### 3.4 Organization of Report
- Brief roadmap of remaining sections

---

## 4. Literature Review / Background

### 4.1 Swarm Intelligence
- Biological inspiration (ant colonies, bird flocking, fish schooling)
- Computational swarm models (Reynolds' Boids, Vicsek model)

### 4.2 Soft Computing Concepts
- **Neural Networks:** MLP architecture, backpropagation, activation functions
- **Recurrent Neural Networks:** LSTM cells, gates (forget/input/output), handling vanishing gradients
- **Evolutionary / Swarm Optimization:** PSO algorithm, velocity–position update rules, inertia weight, cognitive & social coefficients

### 4.3 Related Work
- TrajNet++ benchmark for pedestrian trajectory prediction (Kothari et al., 2021)
- UCI Swarm Behaviour dataset
- Social Force Model, ORCA for collision avoidance

---

## 5. Datasets

### 5.1 UCI Swarm Behaviour Dataset (Team 1)
- Source and description
- 200 agents, 12 features per agent (x, y, xVel, yVel, xA, yA, xS, yS, xC, yC, nAC, nS)
- Three behaviour files: Aligned.csv, Flocking.csv, Grouped.csv
- Binary classification labels (Class: 0/1)
- Dataset statistics (rows, feature distributions)

### 5.2 TrajNet++ / ETH-UCY Trajectory Dataset (Team 2)
- Source: https://github.com/vita-epfl/trajnetplusplusdataset
- Format: frame_id, pedestrian_id, x, y (tab/space separated)
- ETH (biwi_eth, biwi_hotel) and UCY (zara01, zara02, univ) scenes
- Why this dataset suits swarm trajectory prediction

---

## 6. Methodology

### 6.1 Team 1 — Swarm Behaviour Classification

#### 6.1.1 Data Preprocessing
- Column normalization, missing value handling
- Feature extraction from raw agent coordinates
- Train/test splitting strategy

#### 6.1.2 Support Vector Machine (SVM)
- Kernel selection (RBF), hyperparameter tuning (C, gamma)
- Why SVM is effective for high-dimensional swarm data

#### 6.1.3 MLP Neural Network
- Architecture: input layer → hidden layers → output
- Activation functions, optimizer, loss function
- Training procedure and convergence

#### 6.1.4 Random Forest (Baseline Comparison)
- Ensemble learning approach
- Feature importance analysis

#### 6.1.5 PSO-Optimized SVM (Soft Computing Integration)
- Using PSO to tune SVM hyperparameters (C, gamma)
- PSO configuration: particles, iterations, CV folds
- Comparison with default SVM

---

### 6.2 Team 2 — Trajectory Prediction

#### 6.2.1 Data Loading & Preprocessing
- Reading TrajNet++ format (frame_id, ped_id, x, y)
- Agent selection (top-N by track length)
- Min-max normalization to [0, 1]

#### 6.2.2 Sliding Window Sequence Creation
- Reshaping time-series into supervised learning format
- Input: past `seq_len` (x,y) positions → Target: next (x,y)
- Diagram of sliding window approach

#### 6.2.3 LSTM Neural Network Architecture
```
Input (batch, seq_len=8, features=2)
  │
  ▼
LSTM Layer 1 (hidden=128, dropout=0.2)
  │
  ▼
LSTM Layer 2 (hidden=128, dropout=0.2)
  │
  ▼
Last time-step hidden state (batch, 128)
  │
  ▼
FC: Linear(128 → 64) + ReLU + Dropout(0.1)
  │
  ▼
FC: Linear(64 → 2)
  │
  ▼
Output: predicted (x, y)
```

#### 6.2.4 Training Configuration
- Loss function: MSE (Mean Squared Error)
- Optimizer: Adam (lr=1e-3)
- Learning Rate Scheduler: ReduceLROnPlateau
- Train/Val/Test split: 70/15/15
- Epochs: 30, Batch size: 64

#### 6.2.5 Evaluation Metrics
- **ADE (Average Displacement Error):** Mean L2 distance over all predicted points
- **FDE (Final Displacement Error):** L2 distance at the last predicted point
- Loss curve analysis (train vs validation)

---

### 6.3 Team 2 — PSO Pathfinding Optimization

#### 6.3.1 Grid Environment
- 2D grid with randomly placed obstacles
- Start and goal positions
- Obstacle density parameter

#### 6.3.2 Path Representation
- Each particle encodes N intermediate waypoints as continuous (row, col) pairs
- Linear interpolation between waypoints to form complete path

#### 6.3.3 Fitness Function
- `Fitness = path_length + 100 × obstacle_collisions + 50 × dist_to_goal`
- Lower fitness = better path

#### 6.3.4 PSO Update Rules (Key Soft Computing Content)
```
Velocity update:
  v_i(t+1) = w · v_i(t) + c1 · r1 · (pbest_i - x_i(t)) + c2 · r2 · (gbest - x_i(t))

Position update:
  x_i(t+1) = x_i(t) + v_i(t+1)

Where:
  w   = 0.7  (inertia weight — balances exploration vs exploitation)
  c1  = 1.5  (cognitive coefficient — attraction to personal best)
  c2  = 1.5  (social coefficient — attraction to global best)
  r1, r2 = random numbers in [0, 1]
```

#### 6.3.5 Convergence Analysis
- Fitness vs iteration curve
- Effect of particle count and iterations on solution quality

---

### 6.4 Simulation & Visualization
- matplotlib.animation FuncAnimation for 2D swarm animation
- Each robot has distinct colour and fading trajectory trail
- Dark-themed plot for visual clarity
- Both real-time display and GIF export supported

---

## 7. Soft Computing Concepts Applied (Summary Table)

| Concept | Where Applied | Purpose |
|---|---|---|
| **Neural Network (MLP)** | Team 1 — Classification | Classify swarm behaviour states |
| **SVM** | Team 1 — Classification | Baseline classifier for high-dimensional features |
| **PSO (Particle Swarm Optimization)** | Team 1 — Hyperparameter tuning | Optimize SVM's C and gamma parameters |
| **LSTM (Recurrent Neural Network)** | Team 2 — Trajectory Prediction | Learn temporal patterns in agent movement |
| **PSO** | Team 2 — Pathfinding | Find collision-free optimal paths on 2D grid |
| **Swarm Intelligence** | Overall project theme | Bio-inspired coordination of multiple agents |

---

## 8. Results

### 8.1 Team 1 — Classification Results
- Per-model accuracy table (SVM, MLP, RF, PSO-SVM)
- Confusion matrices for each behaviour type
- PCA visualization of feature space
- PSO convergence curve for hyperparameter search
- Key finding: which model performed best and why

### 8.2 Team 2 — Trajectory Prediction Results
- Training loss curve (train MSE vs val MSE over epochs)
- ADE and FDE metrics
- Visual comparison: actual vs predicted trajectories
- Table of hyperparameter configurations tested

### 8.3 Team 2 — PSO Pathfinding Results
- Grid visualization with optimal path overlaid
- Convergence curve (fitness vs iteration)
- Effect of particle count on solution quality
- Path length, number of collisions, total fitness

### 8.4 Visualization
- Screenshots/frames from the 2D swarm animation
- Trajectory trail visualization

---

## 9. Discussion

### 9.1 Analysis of Results
- Compare classification models: MLP vs SVM vs PSO-SVM
- LSTM prediction quality: where it works well and limitations
- PSO convergence characteristics

### 9.2 Soft Computing vs Traditional Approaches
- Advantage of neural networks over rule-based classification
- Advantage of PSO over exhaustive search / grid search
- LSTM's ability to capture temporal dependencies vs simpler methods

### 9.3 Limitations
- Limited to 2D coordinate data (no velocity/acceleration features in LSTM)
- PSO pathfinding on discrete grid (not continuous space)
- Single-step prediction (could extend to multi-step / sequence-to-sequence)
- Computational cost considerations

### 9.4 Future Work
- Social-LSTM or Graph Neural Networks for multi-agent interaction
- Genetic Algorithm comparison for optimization
- Real-time embedded deployment on robot hardware
- 3D trajectory prediction
- Reinforcement learning for adaptive coordination

---

## 10. Conclusion
- Summarize Team 1's classification achievements
- Summarize Team 2's prediction and optimization achievements
- Highlight the role of soft computing (NN, PSO) in solving real-world problems
- Final statement on multi-robot coordination research importance

---

## 11. References
1. Kothari, P., Kreiss, S., & Alahi, A. (2021). Human Trajectory Forecasting in Crowds: A Deep Learning Perspective. IEEE TITS.
2. Pellegrini, S. et al. (2009). You'll Never Walk Alone: Modeling Social Behavior for Multi-Target Tracking. ICCV.
3. Kennedy, J. & Eberhart, R. (1995). Particle Swarm Optimization. ICNN.
4. Hochreiter, S. & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
5. UCI Machine Learning Repository — Swarm Behaviour Dataset.
6. [Additional references as needed]

---

## 12. Appendices

### Appendix A: Project Structure
```
multi-robot-swarm-coordination/
├── data/raw/                          # Raw datasets
│   ├── Swarm Behavior Data/           # Team 1 UCI data
│   └── trajnet/                       # Team 2 TrajNet++ data
├── models/                            # Trained model files
├── outputs/
│   ├── figures/                       # All generated plots
│   └── reports/                       # Metrics JSON, prediction CSVs
├── src/
│   ├── team1_swarm/                   # Team 1 code
│   │   ├── data_utils.py
│   │   ├── models.py
│   │   ├── train.py
│   │   ├── eda.py
│   │   └── visualization.py
│   └── team2_trajectory/              # Team 2 code
│       ├── lstm_trajectory.py         # LSTM prediction
│       ├── pso_pathfinding.py         # PSO optimization
│       └── visualize_swarm.py         # Animation
├── requirements.txt
└── README.md
```

### Appendix B: How to Run the Code
- Step-by-step instructions for each script
- Required dependencies and installation

### Appendix C: Individual Contributions
- Member A: [contribution]
- Member B: [contribution]
- Member C: [contribution]
- Member D: [contribution]
