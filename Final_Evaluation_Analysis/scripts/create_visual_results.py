"""Create side-by-side image comparisons from evaluation outputs.

Example:
python scripts/create_visual_results.py --hr_dir data/High_res --prediction_dir results/existing_50 --output_dir results/visual_results --samples 5
"""
from pathlib import Path
import argparse
import matplotlib.pyplot as plt
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
METHOD_DIRS = [
    ("Original HR", None),
    ("Bicubic", "Bicubic"),
    ("Basic SRCNN", "Basic_SRCNN"),
    ("Fine-tuned SRCNN", "Fine-tuned_SRCNN"),
    ("Residual SRCNN", "Residual_SRCNN"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr_dir", required=True)
    parser.add_argument("--prediction_dir", required=True, help="Folder created by evaluate.py")
    parser.add_argument("--output_dir", default="results/visual_results")
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    hr_dir = Path(args.hr_dir)
    pred_dir = Path(args.prediction_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hr_files = sorted(p for p in hr_dir.iterdir() if p.suffix.lower() in EXTS)
    if not hr_files:
        raise RuntimeError(f"No images found in {hr_dir}")
    if args.samples < 1:
        raise ValueError("--samples must be at least 1")

    successful = 0
    for index, hr_path in enumerate(hr_files[:args.samples], start=1):
        paths = [hr_path]
        paths.extend(pred_dir / folder / f"{hr_path.stem}.png" for _, folder in METHOD_DIRS[1:])
        missing = [p for p in paths if not p.is_file()]
        if missing:
            print(f"Skipping {hr_path.name}; missing: {', '.join(map(str, missing))}")
            continue

        fig, axes = plt.subplots(1, 5, figsize=(20, 5))
        for ax, path, (title, _) in zip(axes, paths, METHOD_DIRS):
            with Image.open(path) as image:
                ax.imshow(image.convert("RGB"))
            ax.set_title(title)
            ax.axis("off")

        fig.suptitle(f"Super-Resolution Comparison: {hr_path.name}")
        plt.tight_layout()
        save_path = output_dir / f"{index:02d}_{hr_path.stem}_comparison.png"
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
        plt.show()
        plt.close()
        successful += 1
        print(f"Saved: {save_path}")

    print(f"\nCreated {successful} visual comparisons in {output_dir.resolve()}")


if __name__ == "__main__":
    main()
