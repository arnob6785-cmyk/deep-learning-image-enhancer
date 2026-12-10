"""Evaluate Bicubic and trained SRCNN models using PSNR and SSIM.

Example:
python scripts/evaluate.py --hr_dir data/High_res --weights_dir models --output_dir results/existing_50

Expected checkpoint files:
  srcnn_model.pth
  srcnn_model_finetuned.pth
  residual_srcnn.pth
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=5, padding=2),
        )

    def forward(self, x):
        return self.network(x)


class ResidualSRCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 3, kernel_size=5, padding=2),
        )
        nn.init.zeros_(self.features[-1].weight)
        nn.init.zeros_(self.features[-1].bias)

    def forward(self, x):
        return x + self.features(x)


def load_checkpoint(model, path, device):
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # compatibility with older PyTorch
        state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def make_bicubic(hr_image, scale):
    w, h = hr_image.size
    small = hr_image.resize(
        (max(1, w // scale), max(1, h // scale)),
        Image.Resampling.BICUBIC,
    )
    return small.resize((w, h), Image.Resampling.BICUBIC)


def image_to_tensor(image, device):
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_array(tensor):
    return (
        tensor.squeeze(0).detach().cpu().permute(1, 2, 0)
        .clamp(0, 1).numpy()
    )


def calculate_metrics(reference, prediction):
    reference = np.clip(reference, 0, 1)
    prediction = np.clip(prediction, 0, 1)
    psnr = peak_signal_noise_ratio(reference, prediction, data_range=1.0)
    ssim = structural_similarity(
        reference, prediction, channel_axis=2, data_range=1.0
    )
    return float(psnr), float(ssim)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hr_dir", required=True, help="Folder containing high-resolution ground-truth images")
    parser.add_argument("--weights_dir", required=True, help="Folder containing the three .pth model weights")
    parser.add_argument("--output_dir", default="results/evaluation", help="Where CSVs and prediction images are saved")
    parser.add_argument("--scale", type=int, default=2, help="Synthetic downsampling scale (default: 2x)")
    args = parser.parse_args()

    hr_dir = Path(args.hr_dir)
    weights_dir = Path(args.weights_dir)
    output_dir = Path(args.output_dir)
    if not hr_dir.is_dir():
        raise FileNotFoundError(f"HR directory not found: {hr_dir}")
    if args.scale < 2:
        raise ValueError("--scale must be at least 2")

    checkpoint_paths = {
        "Basic SRCNN": weights_dir / "srcnn_model.pth",
        "Fine-tuned SRCNN": weights_dir / "srcnn_model_finetuned.pth",
        "Residual SRCNN": weights_dir / "residual_srcnn.pth",
    }
    for name, path in checkpoint_paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing {name} checkpoint: {path}")

    image_paths = sorted(p for p in hr_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not image_paths:
        raise RuntimeError(f"No supported images found in {hr_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Images found: {len(image_paths)}")

    basic_model = load_checkpoint(SRCNN().to(device), checkpoint_paths["Basic SRCNN"], device)
    fine_model = load_checkpoint(SRCNN().to(device), checkpoint_paths["Fine-tuned SRCNN"], device)
    residual_model = load_checkpoint(ResidualSRCNN().to(device), checkpoint_paths["Residual SRCNN"], device)

    models = {
        "Basic SRCNN": basic_model,
        "Fine-tuned SRCNN": fine_model,
        "Residual SRCNN": residual_model,
    }
    prediction_dirs = {
        "Bicubic": output_dir / "Bicubic",
        "Basic SRCNN": output_dir / "Basic_SRCNN",
        "Fine-tuned SRCNN": output_dir / "Fine-tuned_SRCNN",
        "Residual SRCNN": output_dir / "Residual_SRCNN",
    }
    for folder in prediction_dirs.values():
        folder.mkdir(parents=True, exist_ok=True)

    rows = []
    with torch.inference_mode():
        for index, hr_path in enumerate(image_paths, start=1):
            hr_image = Image.open(hr_path).convert("RGB")
            bicubic_image = make_bicubic(hr_image, args.scale)
            hr = np.asarray(hr_image, dtype=np.float32) / 255.0
            bicubic = np.asarray(bicubic_image, dtype=np.float32) / 255.0

            x = image_to_tensor(bicubic_image, device)
            predictions = {"Bicubic": bicubic}
            for model_name, model in models.items():
                predictions[model_name] = tensor_to_array(model(x))

            for method, prediction in predictions.items():
                psnr, ssim = calculate_metrics(hr, prediction)
                rows.append({
                    "Image": hr_path.name,
                    "Model": method,
                    "PSNR (dB)": psnr,
                    "SSIM": ssim,
                })
                output_image = Image.fromarray(
                    (np.clip(prediction, 0, 1) * 255).round().astype(np.uint8)
                )
                output_image.save(prediction_dirs[method] / f"{hr_path.stem}.png")

            print(f"Processed {index}/{len(image_paths)}: {hr_path.name}")

    individual = pd.DataFrame(rows)
    summary = (
        individual.groupby("Model")[["PSNR (dB)", "SSIM"]]
        .mean().reindex(["Bicubic", "Basic SRCNN", "Fine-tuned SRCNN", "Residual SRCNN"])
        .reset_index()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    individual.to_csv(output_dir / "individual_results.csv", index=False)
    summary.to_csv(output_dir / "average_results.csv", index=False)

    print("\nAverage evaluation results:")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved results and predictions to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
