from pathlib import Path
import json
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from residual_srcnn_model import ResidualSRCNN


# Configuration
HR_DIR = Path("dataset/HR")
LR_DIR = Path("dataset/LR")
SPLIT_FILE = Path("dataset/split.json")

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

PATCH_SIZE = 64
PATCHES_PER_IMAGE = 10
BATCH_SIZE = 8
EPOCHS = 20
LEARNING_RATE = 0.0001
SEED = 42

DEVICE = torch.device("cpu")

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)


def image_to_tensor(image):
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class TrainingDataset(Dataset):

    def __init__(self, filenames):
        self.filenames = filenames

    def __len__(self):
        return len(self.filenames) * PATCHES_PER_IMAGE

    def __getitem__(self, index):

        filename = self.filenames[index // PATCHES_PER_IMAGE]

        hr = Image.open(HR_DIR / filename).convert("RGB")
        lr = Image.open(LR_DIR / filename).convert("RGB")

        if hr.size != lr.size:
            raise ValueError(f"Dimension mismatch: {filename}")

        width, height = hr.size

        left = random.randint(0, width - PATCH_SIZE)
        top = random.randint(0, height - PATCH_SIZE)

        box = (
            left, top,
            left + PATCH_SIZE,
            top + PATCH_SIZE
        )

        hr_patch = hr.crop(box)
        lr_patch = lr.crop(box)

        if random.random() > 0.5:
            hr_patch = hr_patch.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )
            lr_patch = lr_patch.transpose(
                Image.Transpose.FLIP_LEFT_RIGHT
            )

        if random.random() > 0.5:
            hr_patch = hr_patch.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )
            lr_patch = lr_patch.transpose(
                Image.Transpose.FLIP_TOP_BOTTOM
            )

        return (
            image_to_tensor(lr_patch),
            image_to_tensor(hr_patch)
        )


def validate(model, filenames, criterion):

    model.eval()

    total_loss = 0.0
    psnr_scores = []

    with torch.no_grad():

        for filename in filenames:

            lr = Image.open(LR_DIR / filename).convert("RGB")
            hr = Image.open(HR_DIR / filename).convert("RGB")

            if lr.size != hr.size:
                raise ValueError(f"Dimension mismatch: {filename}")

            lr_tensor = image_to_tensor(lr).unsqueeze(0)
            hr_tensor = image_to_tensor(hr).unsqueeze(0)

            prediction = model(lr_tensor)

            loss = criterion(prediction, hr_tensor)
            total_loss += loss.item()

            prediction = torch.clamp(prediction, 0, 1)

            mse = torch.mean(
                (prediction - hr_tensor) ** 2
            ).item()

            psnr = (
                float("inf")
                if mse == 0
                else 10 * np.log10(1.0 / mse)
            )

            psnr_scores.append(psnr)

    return (
        total_loss / len(filenames),
        float(np.mean(psnr_scores))
    )


def main():

    with open(SPLIT_FILE, "r") as file:
        split = json.load(file)

    train_files = split["train"]
    validation_files = split["validation"]

    print("Training images:", len(train_files))
    print("Validation images:", len(validation_files))
    print("Device:", DEVICE)

    dataset = TrainingDataset(train_files)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    model = ResidualSRCNN().to(DEVICE)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_loss = float("inf")
    history = []

    print("\nStarting Residual SRCNN training...\n")

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0.0

        for lr_batch, hr_batch in loader:

            lr_batch = lr_batch.to(DEVICE)
            hr_batch = hr_batch.to(DEVICE)

            optimizer.zero_grad()

            prediction = model(lr_batch)

            loss = criterion(prediction, hr_batch)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(loader)

        val_loss, val_psnr = validate(
            model,
            validation_files,
            criterion
        )

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss,
            "validation_psnr": val_psnr
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f} "
            f"Val PSNR: {val_psnr:.4f} dB"
        )

        if val_loss < best_loss:

            best_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / "residual_srcnn_best.pth"
            )

            print("Best residual model saved!")

    with open(
        OUTPUT_DIR / "residual_training_history.json", "w"
    ) as file:
        json.dump(history, file, indent=4)

    print("\nResidual SRCNN training completed!")
    print("Best validation loss:", best_loss)
    print("Model saved: models/residual_srcnn_best.pth")
    print("History saved: outputs/residual_training_history.json")


if __name__ == "__main__":
    main()
