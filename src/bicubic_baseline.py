from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HR_DIR = Path("dataset/HR")
LR_DIR = Path("dataset/LR")
OUTPUT_DIR = Path("outputs/bicubic")
SPLIT_FILE = Path("dataset/split.json")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_psnr(hr, sr):
    mse = np.mean((hr - sr) ** 2)

    if mse == 0:
        return float("inf")

    return float(10 * np.log10(1.0 / mse))


def calculate_ssim(hr, sr):
    # Convert HWC images to BCHW tensors
    x = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(sr).permute(2, 0, 1).unsqueeze(0)

    # Gaussian window
    size = 11
    sigma = 1.5

    coords = torch.arange(size, dtype=torch.float32) - size // 2
    gaussian = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gaussian = gaussian / gaussian.sum()

    window = gaussian[:, None] * gaussian[None, :]
    window = window.expand(3, 1, size, size).contiguous()

    # Reflect padding
    x = F.pad(x, (5, 5, 5, 5), mode="reflect")
    y = F.pad(y, (5, 5, 5, 5), mode="reflect")

    mu_x = F.conv2d(x, window, groups=3)
    mu_y = F.conv2d(y, window, groups=3)

    mu_x_sq = mu_x ** 2
    mu_y_sq = mu_y ** 2
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.conv2d(x * x, window, groups=3) - mu_x_sq
    sigma_y_sq = F.conv2d(y * y, window, groups=3) - mu_y_sq
    sigma_xy = F.conv2d(x * y, window, groups=3) - mu_xy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    ssim_map = (
        (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    ) / (
        (mu_x_sq + mu_y_sq + c1) *
        (sigma_x_sq + sigma_y_sq + c2)
    )

    return float(ssim_map.mean().item())


def load_image(path):
    image = Image.open(path).convert("RGB")
    return np.asarray(image, dtype=np.float32) / 255.0


def main():
    with open(SPLIT_FILE, "r") as file:
        split = json.load(file)

    validation_images = split["validation"]

    psnr_scores = []
    ssim_scores = []

    for filename in validation_images:
        hr_path = HR_DIR / filename
        lr_path = LR_DIR / filename

        if not hr_path.exists() or not lr_path.exists():
            raise FileNotFoundError(f"Missing image pair: {filename}")

        hr_image = Image.open(hr_path).convert("RGB")
        lr_image = Image.open(lr_path).convert("RGB")

        # Resize LR to HR dimensions only when necessary.
        # Otherwise, use the supplied LR image directly.
        if lr_image.size != hr_image.size:
            lr_image = lr_image.resize(
                hr_image.size,
                Image.Resampling.BICUBIC
            )

        output_path = OUTPUT_DIR / filename
        lr_image.save(output_path)

        hr = np.asarray(hr_image, dtype=np.float32) / 255.0
        sr = np.asarray(lr_image, dtype=np.float32) / 255.0

        psnr = calculate_psnr(hr, sr)
        ssim = calculate_ssim(hr, sr)

        psnr_scores.append(psnr)
        ssim_scores.append(ssim)

        print(
            f"{filename} | "
            f"PSNR: {psnr:.4f} | "
            f"SSIM: {ssim:.4f}"
        )

    results = {
        "method": "Provided LR / Bicubic resize baseline",
        "validation_images": len(validation_images),
        "average_psnr": float(np.mean(psnr_scores)),
        "average_ssim": float(np.mean(ssim_scores))
    }

    with open("outputs/bicubic_metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    print("\nBICUBIC BASELINE RESULTS")
    print("------------------------")
    print("Validation images:", len(validation_images))
    print(f"Average PSNR: {results['average_psnr']:.4f} dB")
    print(f"Average SSIM: {results['average_ssim']:.4f}")
    print("Saved: outputs/bicubic_metrics.json")
    print("Saved images:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
