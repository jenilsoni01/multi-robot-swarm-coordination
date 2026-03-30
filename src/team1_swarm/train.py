from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split

from .data_utils import infer_target_column, load_dataframe, preprocess_xy, resolve_data_paths
from .models import build_model, tune_svm_with_pso
from .visualization import save_class_distribution, save_confusion_matrix, save_pca_projection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train Team 1 swarm behavior classifier")
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to dataset file or a directory of dataset files",
    )
    parser.add_argument(
        "--target-col",
        default=None,
        help="Target label column name (optional, auto-detected if omitted)",
    )
    parser.add_argument(
        "--model",
        default="svm",
        choices=["svm", "mlp", "rf"],
        help="Model to train",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--use-pso",
        action="store_true",
        help="Use Particle Swarm Optimization for SVM C and gamma tuning",
    )
    parser.add_argument(
        "--pso-particles",
        type=int,
        default=12,
        help="Number of PSO particles (lower is faster)",
    )
    parser.add_argument(
        "--pso-iterations",
        type=int,
        default=20,
        help="Number of PSO iterations (lower is faster)",
    )
    parser.add_argument(
        "--pso-cv",
        type=int,
        default=3,
        help="Cross-validation folds for PSO objective (lower is faster)",
    )
    parser.add_argument(
        "--pso-sample-size",
        type=int,
        default=0,
        help=(
            "Optional sample size used only for PSO tuning on training data. "
            "Use 0 to disable sampling."
        ),
    )
    parser.add_argument("--models-dir", default="models", help="Directory to save model")
    parser.add_argument("--output-dir", default="outputs", help="Directory to save outputs")
    return parser


def _slug_name(path: Path) -> str:
    return path.stem.strip().lower().replace(" ", "_")


def _experiment_name(args) -> str:
    if args.model == "svm" and args.use_pso:
        return "svm_pso"
    return args.model


def _train_single_dataset(
    data_file: Path,
    args,
    model_dir: Path,
    report_dir: Path,
    figure_dir: Path,
) -> Dict[str, Any]:
    experiment_name = _experiment_name(args)
    dataset_slug = _slug_name(data_file)

    df = load_dataframe(data_file)
    target_col = args.target_col or infer_target_column(df)
    x, y = preprocess_xy(df, target_col)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=args.test_size,
        stratify=y,
        random_state=args.random_state,
    )

    svm_params = None
    pso_payload = None
    if args.model == "svm" and args.use_pso:
        x_pso = x_train
        y_pso = y_train
        sampled = False
        if args.pso_sample_size and args.pso_sample_size > 0 and args.pso_sample_size < len(x_train):
            # Lightweight tuning option: optimize SVM hyperparameters on a stratified subset.
            x_pso, _, y_pso, _ = train_test_split(
                x_train,
                y_train,
                train_size=args.pso_sample_size,
                stratify=y_train,
                random_state=args.random_state,
            )
            sampled = True

        pso_result = tune_svm_with_pso(
            x_pso,
            y_pso,
            cv=args.pso_cv,
            particles=args.pso_particles,
            iterations=args.pso_iterations,
            random_state=args.random_state,
        )
        svm_params = {"C": pso_result.c, "gamma": pso_result.gamma}
        pso_payload = {
            "sampled": sampled,
            "sample_size": int(len(x_pso)),
            "particles": args.pso_particles,
            "iterations": args.pso_iterations,
            "cv": args.pso_cv,
            "best_C": pso_result.c,
            "best_gamma": pso_result.gamma,
            "best_cv_f1_macro": pso_result.best_f1_macro,
        }

    model = build_model(args.model, random_state=args.random_state, svm_params=svm_params)
    model.fit(x_train, y_train)

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    cls_report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)

    model_path = model_dir / f"{experiment_name}_{dataset_slug}_team1_model.joblib"
    metrics_path = report_dir / f"metrics_{experiment_name}_{dataset_slug}.json"
    cm_path = figure_dir / f"confusion_matrix_{experiment_name}_{dataset_slug}.png"

    joblib.dump(model, model_path)
    save_confusion_matrix(y_test, y_pred, cm_path)

    save_class_distribution(y, figure_dir / f"class_distribution_{dataset_slug}.png")
    save_pca_projection(x, y, figure_dir / f"pca_projection_{dataset_slug}.png")

    payload = {
        "dataset_file": str(data_file),
        "model": args.model,
        "experiment": experiment_name,
        "use_pso": bool(args.use_pso),
        "target_column": target_col,
        "dataset_rows": int(x.shape[0]),
        "dataset_features": int(x.shape[1]),
        "test_size": args.test_size,
        "random_state": args.random_state,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "classification_report": cls_report,
    }
    if pso_payload is not None:
        payload["pso"] = pso_payload

    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Training complete for: {data_file.name}")
    print(f"Detected target column: {target_col}")
    print(f"Model saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Confusion matrix saved to: {cm_path}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-macro: {f1_macro:.4f}")

    return {
        "dataset_file": str(data_file),
        "dataset_slug": dataset_slug,
        "accuracy": accuracy,
        "f1_macro": f1_macro,
        "metrics_path": str(metrics_path),
        "model_path": str(model_path),
    }


def main() -> None:
    args = build_parser().parse_args()
    experiment_name = _experiment_name(args)

    model_dir = Path(args.models_dir)
    report_dir = Path(args.output_dir) / "reports"
    figure_dir = Path(args.output_dir) / "figures"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    data_files = resolve_data_paths(args.data_path)

    results: List[Dict[str, Any]] = []
    for data_file in data_files:
        results.append(_train_single_dataset(data_file, args, model_dir, report_dir, figure_dir))

    aggregate_path = report_dir / f"metrics_{experiment_name}_aggregate.json"
    aggregate_payload = {
        "model": args.model,
        "experiment": experiment_name,
        "use_pso": bool(args.use_pso),
        "num_datasets": len(results),
        "datasets": results,
        "mean_accuracy": float(sum(r["accuracy"] for r in results) / len(results)),
        "mean_f1_macro": float(sum(r["f1_macro"] for r in results) / len(results)),
    }
    aggregate_path.write_text(json.dumps(aggregate_payload, indent=2), encoding="utf-8")
    print(f"Aggregate report saved to: {aggregate_path}")


if __name__ == "__main__":
    main()
