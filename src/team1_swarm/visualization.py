from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix


sns.set_theme(style="whitegrid")


def save_class_distribution(y, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    counts = y.value_counts().sort_values(ascending=False)
    labels = counts.index.astype(str)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=labels, y=counts.values, hue=labels, palette="viridis", legend=False)
    plt.title("Class Distribution")
    plt.xlabel("Class")
    plt.ylabel("Count")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_pca_projection(x, y, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    pca = PCA(n_components=2, random_state=42)
    reduced = pca.fit_transform(x)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        x=reduced[:, 0],
        y=reduced[:, 1],
        hue=y.astype(str),
        s=18,
        alpha=0.75,
        linewidth=0,
        legend="full",
    )
    plt.title("PCA Projection of Swarm Features")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def save_confusion_matrix(y_true, y_pred, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels = sorted(set(y_true.astype(str)).union(set(y_pred.astype(str))))
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    plt.figure(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(cmap="Blues", colorbar=False)
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()
