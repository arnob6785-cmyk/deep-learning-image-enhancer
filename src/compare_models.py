from pathlib import Path
import json
from PIL import Image, ImageDraw

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# Load evaluation results
files = {
    "Provided LR": OUTPUT_DIR / "bicubic_metrics.json",
    "SRCNN": OUTPUT_DIR / "srcnn_metrics.json",
    "Fine-tuned SRCNN": OUTPUT_DIR / "finetuned_srcnn_metrics.json",
    "Residual SRCNN": OUTPUT_DIR / "residual_srcnn_metrics.json"
}
results = {}

for name, path in files.items():
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")

    with open(path, "r") as file:
        results[name] = json.load(file)

# Print comparison table
print("\nFINAL MODEL COMPARISON")
print("-" * 65)
print(f"{'Method':<22}{'PSNR (dB)':<18}{'SSIM':<15}")
print("-" * 65)

for name, result in results.items():
    print(
        f"{name:<22}"
        f"{result['average_psnr']:<18.4f}"
        f"{result['average_ssim']:<15.4f}"
    )

# Save combined results
comparison = {
    name: {
        "PSNR": result["average_psnr"],
        "SSIM": result["average_ssim"]
    }
    for name, result in results.items()
}

with open(OUTPUT_DIR / "final_comparison.json", "w") as file:
    json.dump(comparison, file, indent=4)

# Draw comparison graph using Pillow
WIDTH = 1100
HEIGHT = 650

image = Image.new("RGB", (WIDTH, HEIGHT), "white")
draw = ImageDraw.Draw(image)

draw.text((350, 25), "Model Performance Comparison", fill="black")

methods = list(results.keys())
metrics = [
    ("PSNR (dB)", "average_psnr"),
    ("SSIM", "average_ssim")
]

for chart_index, (title, key) in enumerate(metrics):

    top = 100 + chart_index * 270
    left = 240
    chart_width = 700
    bar_height = 42
    gap = 22

    values = [
        results[name][key]
        for name in methods
    ]

    maximum = max(values) * 1.15

    draw.text((left, top - 35), title, fill="black")

    for i, (name, value) in enumerate(zip(methods, values)):

        y = top + i * (bar_height + gap)

        draw.text((20, y + 12), name, fill="black")

        bar_width = int((value / maximum) * chart_width)

        draw.rectangle(
            (left, y, left + bar_width, y + bar_height),
            fill=(65, 130, 180)
        )

        draw.text(
            (left + bar_width + 10, y + 12),
            f"{value:.4f}",
            fill="black"
        )

image.save(OUTPUT_DIR / "model_comparison.png")

print("\nComparison completed!")
print("Saved: outputs/final_comparison.json")
print("Saved: outputs/model_comparison.png")
