"""Create PSNR and SSIM comparison graphs from evaluation summary CSV files.

Example:
python scripts/create_graphs.py --results results/existing_50/average_results.csv results/new_10/average_results.csv --labels "Existing 50 Images" "New 10 Images"
"""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib.pyplot as plt

MODEL_ORDER = ["Bicubic", "Basic SRCNN", "Fine-tuned SRCNN", "Residual SRCNN"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", required=True, help="One or more average_results.csv files")
    parser.add_argument("--labels", nargs="+", help="Dataset labels in the same order as --results")
    parser.add_argument("--output_dir", default="results/graphs")
    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.results):
        parser.error("--labels must have the same number of entries as --results")

    frames = []
    for i, csv_path in enumerate(args.results):
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        required = {"Model", "PSNR (dB)", "SSIM"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path} must contain columns: {sorted(required)}")
        label = args.labels[i] if args.labels else path.parent.name
        df["Evaluation"] = label
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    combined.to_csv(Path(args.output_dir) / "combined_comparison.csv", index=False) if Path(args.output_dir).exists() else None

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output / "combined_comparison.csv", index=False)

    for metric, title, ylabel, filename in [
        ("PSNR (dB)", "Average PSNR Comparison", "PSNR (dB)", "PSNR_comparison.png"),
        ("SSIM", "Average SSIM Comparison", "SSIM", "SSIM_comparison.png"),
    ]:
        pivot = combined.pivot(index="Model", columns="Evaluation", values=metric)
        pivot = pivot.reindex([m for m in MODEL_ORDER if m in pivot.index])
        ax = pivot.plot(kind="bar", figsize=(10, 5))
        ax.set_title(title)
        ax.set_xlabel("Method")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=15, ha="right")
        plt.tight_layout()
        plt.savefig(output / filename, dpi=300, bbox_inches="tight")
        plt.show()
        plt.close()
        print(f"Saved: {output / filename}")

    print(f"Combined table saved: {output / 'combined_comparison.csv'}")


if __name__ == "__main__":
    main()
