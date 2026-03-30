from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


@dataclass
class PsoResult:
    c: float
    gamma: float
    best_f1_macro: float


def build_model(model_name: str, random_state: int = 42, svm_params: Dict[str, float] | None = None):
    name = model_name.lower()

    if name == "svm":
        params = svm_params or {"C": 10.0, "gamma": "scale"}
        return make_pipeline(
            StandardScaler(),
            SVC(
                kernel="rbf",
                C=params["C"],
                gamma=params["gamma"],
                class_weight="balanced",
                probability=False,
            ),
        )

    if name == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(256, 128),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                learning_rate_init=1e-3,
                early_stopping=True,
                max_iter=350,
                random_state=random_state,
            ),
        )

    if name == "rf":
        return RandomForestClassifier(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            class_weight="balanced_subsample",
            random_state=random_state,
            n_jobs=-1,
        )

    raise ValueError("Unsupported model. Choose from: svm, mlp, rf")


def tune_svm_with_pso(
    x,
    y,
    cv: int = 3,
    particles: int = 12,
    iterations: int = 20,
    random_state: int = 42,
) -> PsoResult:
    rng = np.random.default_rng(random_state)

    # Search space in log10 scale.
    lower = np.array([-3.0, -4.0])
    upper = np.array([3.0, 1.0])

    positions = rng.uniform(lower, upper, size=(particles, 2))
    velocities = np.zeros((particles, 2))

    personal_best_pos = positions.copy()
    personal_best_loss = np.full(particles, np.inf)

    global_best_pos = positions[0].copy()
    global_best_loss = np.inf

    inertia = 0.72
    cognitive = 1.49
    social = 1.49

    for _ in range(iterations):
        for i in range(particles):
            c_value = 10 ** positions[i, 0]
            gamma_value = 10 ** positions[i, 1]

            model = make_pipeline(
                StandardScaler(),
                SVC(
                    kernel="rbf",
                    C=float(c_value),
                    gamma=float(gamma_value),
                    class_weight="balanced",
                ),
            )

            score = cross_val_score(
                model,
                x,
                y,
                cv=cv,
                n_jobs=-1,
                scoring="f1_macro",
            ).mean()

            loss = -float(score)
            if loss < personal_best_loss[i]:
                personal_best_loss[i] = loss
                personal_best_pos[i] = positions[i].copy()

            if loss < global_best_loss:
                global_best_loss = loss
                global_best_pos = positions[i].copy()

        r1 = rng.random((particles, 2))
        r2 = rng.random((particles, 2))

        velocities = (
            inertia * velocities
            + cognitive * r1 * (personal_best_pos - positions)
            + social * r2 * (global_best_pos - positions)
        )

        positions = positions + velocities
        positions = np.clip(positions, lower, upper)

    best_c = float(10 ** global_best_pos[0])
    best_gamma = float(10 ** global_best_pos[1])
    best_f1 = float(-global_best_loss)

    return PsoResult(c=best_c, gamma=best_gamma, best_f1_macro=best_f1)
