"""Generate a Markdown evaluation report from one or more average-results CSV files.

Example:
python scripts/generate_report.py --results results/existing_50/average_results.csv results/new_10/average_results.csv --labels "Existing 50 Images" "New 10 Images" --output evaluation_report.md
"""
from pathlib import Path
import argparse
import pandas as pd

ORDER = ["Bicubic", "Basic SRCNN", "Fine-tuned SRCNN", "Residual SRCNN"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+")
    parser.add_argument("--output", default="evaluation_report.md")
    args = parser.parse_args()

    if args.labels and len(args.labels) != len(args.results):
        parser.error("--labels must match the number of --results files")

    sections = [
        "# Evaluation and Analysis Report",
        "",
        "## 1. Objective",
        "This evaluation compares Bicubic interpolation, Basic SRCNN, Fine-tuned SRCNN, and Residual SRCNN for single-image super-resolution.",
        "",
        "## 2. Evaluation Metrics",
        "- **PSNR (Peak Signal-to-Noise Ratio):** measures pixel-level reconstruction error. A higher value generally indicates lower distortion.",
        "- **SSIM (Structural Similarity Index):** measures similarity in image structure, luminance, and contrast. Values closer to 1 indicate greater structural similarity.",
        "",
        "## 3. Results and Method Comparison",
    ]

    all_frames = []
    for i, csv_path in enumerate(args.results):
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        df = pd.read_csv(path)
        if not {"Model", "PSNR (dB)", "SSIM"}.issubset(df.columns):
            raise ValueError(f"{path} must contain Model, PSNR (dB), and SSIM columns")
        label = args.labels[i] if args.labels else path.parent.name
        df = df.copy()
        df["Evaluation"] = label
        all_frames.append(df)
        sections.extend([
            "",
            f"### {label}",
            "",
            "| Method | Average PSNR (dB) | Average SSIM |",
            "|---|---:|---:|",
        ])
        df = df.set_index("Model")
        for method in ORDER:
            if method in df.index:
                row = df.loc[method]
                sections.append(f"| {method} | {row['PSNR (dB)']:.4f} | {row['SSIM']:.4f} |")
        best_psnr = df["PSNR (dB)"].idxmax()
        best_ssim = df["SSIM"].idxmax()
        sections.append(f"\nBest PSNR: **{best_psnr}**. Best SSIM: **{best_ssim}**.")

    combined = pd.concat(all_frames, ignore_index=True)
    sections.extend([
        "",
        "## 4. Analysis",
        "Compare the methods using both metrics. Higher PSNR and SSIM indicate better reconstruction quality. Discuss whether the same method leads in both metrics and whether the result is consistent across the evaluation datasets.",
        "",
        "## 5. Visual Results",
        "Refer to the generated side-by-side comparison images in the visual-results folder. Compare edge sharpness, texture details, and possible artifacts against the original high-resolution image.",
        "",
        "## 6. Conclusion",
        "State which method performed best based on the measured results. Mention any limitations, including dataset size, image content, and the selected downsampling scale.",
        "",
        "> Note: This report is generated from the supplied CSV results. Do not claim that a method is better unless the measured PSNR/SSIM values support that conclusion.",
        "",
    ])

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(sections), encoding="utf-8")
    print(f"Report saved to: {output.resolve()}")


if __name__ == "__main__":
    main()
