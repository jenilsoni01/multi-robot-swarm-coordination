from __future__ import annotations

import argparse
from pathlib import Path

from .data_utils import infer_target_column, load_dataframe, preprocess_xy, resolve_data_paths
from .visualization import save_class_distribution, save_pca_projection


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EDA for Team 1 swarm behavior dataset")
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to input dataset file or a directory of dataset files",
    )
    parser.add_argument(
        "--target-col",
        default=None,
        help="Target label column name (optional, auto-detected if omitted)",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Directory to store reports and plots",
    )
    return parser


def _slug_name(path: Path) -> str:
    return path.stem.strip().lower().replace(" ", "_")


def main() -> None:
    args = build_parser().parse_args()

    output_dir = Path(args.output_dir)
    report_dir = output_dir / "reports"
    figure_dir = output_dir / "figures"
    report_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    data_files = resolve_data_paths(args.data_path)

    aggregate_lines = [
        "Team 1 Swarm Behavior EDA Summary",
        "=" * 40,
        f"Total dataset files processed: {len(data_files)}",
        "",
    ]

    for data_file in data_files:
        dataset_slug = _slug_name(data_file)

        df = load_dataframe(data_file)
        target_col = args.target_col or infer_target_column(df)
        x, y = preprocess_xy(df, target_col)

        save_class_distribution(y, figure_dir / f"class_distribution_{dataset_slug}.png")
        save_pca_projection(x, y, figure_dir / f"pca_projection_{dataset_slug}.png")

        class_counts = y.value_counts()
        lines = [
            f"Team 1 EDA Summary: {data_file.name}",
            "=" * 40,
            f"Rows (after cleaning): {x.shape[0]}",
            f"Feature columns: {x.shape[1]}",
            f"Target column: {target_col}",
            "",
            "Class counts:",
        ]
        lines.extend([f"- {cls}: {count}" for cls, count in class_counts.items()])

        summary_path = report_dir / f"eda_summary_{dataset_slug}.txt"
        summary_path.write_text("\n".join(lines), encoding="utf-8")

        aggregate_lines.extend(
            [
                f"Dataset: {data_file.name}",
                f"- Rows: {x.shape[0]}",
                f"- Features: {x.shape[1]}",
                f"- Target column: {target_col}",
                f"- Summary file: {summary_path}",
                "",
            ]
        )

        print(f"EDA complete for: {data_file.name}")
        print(f"Detected target column: {target_col}")
        print(f"Cleaned dataset shape: {x.shape}")
        print(f"Summary report: {summary_path}")

    aggregate_path = report_dir / "eda_summary_aggregate.txt"
    aggregate_path.write_text("\n".join(aggregate_lines), encoding="utf-8")

    print(f"Aggregate summary report: {aggregate_path}")
    print(f"Plots saved to: {figure_dir}")


if __name__ == "__main__":
    main()
