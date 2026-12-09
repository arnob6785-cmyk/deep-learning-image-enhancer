
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from residual_srcnn_model import ResidualSRCNN


HR_DIR = Path("dataset/HR")
LR_DIR = Path("dataset/LR")
MODEL_PATH = Path("models/residual_srcnn_best.pth")
SPLIT_FILE = Path("dataset/split.json")

OUTPUT_DIR = Path("outputs/residual_srcnn")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")


def load_tensor(image):
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0)


def calculate_psnr(hr, sr):
    mse = np.mean((hr - sr) ** 2)

    if mse == 0:
        return float("inf")

    return float(10 * np.log10(1.0 / mse))


def calculate_ssim(hr, sr):

    x = torch.from_numpy(hr).permute(2, 0, 1).unsqueeze(0)
    y = torch.from_numpy(sr).permute(2, 0, 1).unsqueeze(0)

    size = 11
    sigma = 1.5

    coords = torch.arange(size, dtype=torch.float32) - size // 2
    gaussian = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    gaussian = gaussian / gaussian.sum()

    window = gaussian[:, None] * gaussian[None, :]
    window = window.expand(3, 1, size, size).contiguous()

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


def main():

    with open(SPLIT_FILE, "r") as file:
        split = json.load(file)

    validation_files = split["validation"]

    model = ResidualSRCNN().to(DEVICE)

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=DEVICE)
    )

    model.eval()

    psnr_scores = []
    ssim_scores = []

    print("Evaluating Residual SRCNN...")
    print("Validation images:", len(validation_files))
    print()

    with torch.no_grad():

        for filename in validation_files:

            hr_image = Image.open(
                HR_DIR / filename
            ).convert("RGB")

            lr_image = Image.open(
                LR_DIR / filename
            ).convert("RGB")

            if hr_image.size != lr_image.size:
                raise ValueError(
                    f"Dimension mismatch: {filename}"
                )

            hr_tensor = load_tensor(hr_image).to(DEVICE)
            lr_tensor = load_tensor(lr_image).to(DEVICE)

            prediction = model(lr_tensor)
            prediction = torch.clamp(prediction, 0, 1)

            prediction_array = (
                prediction.squeeze(0)
                .permute(1, 2, 0)
                .cpu()
                .numpy()
            )

            hr_array = (
                np.asarray(hr_image, dtype=np.float32) / 255.0
            )

            psnr = calculate_psnr(
                hr_array,
                prediction_array
            )

            ssim = calculate_ssim(
                hr_array,
                prediction_array
            )

            psnr_scores.append(psnr)
            ssim_scores.append(ssim)

            output_image = Image.fromarray(
                np.clip(
                    prediction_array * 255.0,
                    0,
                    255
                ).astype(np.uint8)
            )

            output_image.save(OUTPUT_DIR / filename)

            print(
                f"{filename} | "
                f"PSNR: {psnr:.4f} | "
                f"SSIM: {ssim:.4f}"
            )

    results = {
        "method": "Residual SRCNN",
        "validation_images": len(validation_files),
        "average_psnr": float(np.mean(psnr_scores)),
        "average_ssim": float(np.mean(ssim_scores))
    }

    with open(
        "outputs/residual_srcnn_metrics.json", "w"
    ) as file:
        json.dump(results, file, indent=4)

    print("\nRESIDUAL SRCNN EVALUATION RESULTS")
    print("--------------------------------")
    print("Validation images:", len(validation_files))
    print(f"Average PSNR: {results['average_psnr']:.4f} dB")
    print(f"Average SSIM: {results['average_ssim']:.4f}")
    print("Saved: outputs/residual_srcnn_metrics.json")
    print("Enhanced images:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
