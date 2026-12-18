from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image

from srcnn_model import SRCNN

# ---------------- CONFIGURATION ----------------

HR_DIR = Path("dataset/HR")
LR_DIR = Path("dataset/LR")
SPLIT_FILE = Path("dataset/split.json")

MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs")

MODEL_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 0.0001
PATCH_SIZE = 64
PATCHES_PER_IMAGE = 10

DEVICE = torch.device("cpu")
torch.manual_seed(42)
np.random.seed(42)

# ---------------- IMAGE CONVERSION ----------------

def image_to_tensor(image):
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)

# ---------------- DATASET ----------------

class FineTuneDataset(Dataset):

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

        left = np.random.randint(0, width - PATCH_SIZE + 1)
        top = np.random.randint(0, height - PATCH_SIZE + 1)

        box = (left, top, left + PATCH_SIZE, top + PATCH_SIZE)

        hr = hr.crop(box)
        lr = lr.crop(box)

        if np.random.random() > 0.5:
            hr = hr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            lr = lr.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        return image_to_tensor(lr), image_to_tensor(hr)

# ---------------- VALIDATION ----------------

def validate(model, filenames, criterion):
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for filename in filenames:
            lr = Image.open(LR_DIR / filename).convert("RGB")
            hr = Image.open(HR_DIR / filename).convert("RGB")

            lr_tensor = image_to_tensor(lr).unsqueeze(0)
            hr_tensor = image_to_tensor(hr).unsqueeze(0)

            prediction = model(lr_tensor)
            total_loss += criterion(prediction, hr_tensor).item()

    return total_loss / len(filenames)

# ---------------- MAIN ----------------

def main():

    with open(SPLIT_FILE, "r") as f:
        split = json.load(f)

    train_files = split["train"]
    val_files = split["validation"]

    print("Training images:", len(train_files))
    print("Validation images:", len(val_files))
    print("Device:", DEVICE)

    dataset = FineTuneDataset(train_files)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    model = SRCNN().to(DEVICE)

    checkpoint = MODEL_DIR / "srcnn_best.pth"

    if not checkpoint.exists():
        raise FileNotFoundError("Basic SRCNN checkpoint not found!")

    model.load_state_dict(
        torch.load(checkpoint, map_location=DEVICE, weights_only=True)
    )

    print("Basic SRCNN checkpoint loaded successfully!")

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_loss = float("inf")
    history = []

    print("\nStarting Fine-tuning...\n")

    for epoch in range(EPOCHS):

        model.train()
        running_loss = 0.0

        for lr_batch, hr_batch in loader:

            optimizer.zero_grad()

            prediction = model(lr_batch)
            loss = criterion(prediction, hr_batch)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / len(loader)
        val_loss = validate(model, val_files, criterion)

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "validation_loss": val_loss
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | "
            f"Validation Loss: {val_loss:.6f}"
        )

        if val_loss < best_loss:
            best_loss = val_loss

            torch.save(
                model.state_dict(),
                MODEL_DIR / "srcnn_finetuned_best.pth"
            )

            print("Best Fine-tuned model saved!")

    with open(OUTPUT_DIR / "finetuning_history.json", "w") as f:
        json.dump(history, f, indent=4)

    print("\nFine-tuning completed!")
    print("Best validation loss:", best_loss)
    print("Model saved: models/srcnn_finetuned_best.pth")

if __name__ == "__main__":
    main()
