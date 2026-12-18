from pathlib import Path
import random
import json

# Dataset folders
HR_DIR = Path("dataset/HR")
LR_DIR = Path("dataset/LR")

# Output file
OUTPUT_FILE = Path("dataset/split.json")

# Reproducible split
SEED = 42
TRAIN_RATIO = 0.8

# Supported image formats
EXTENSIONS = {".jpg", ".jpeg", ".png"}

def get_images(folder):
    return sorted(
        file.name
        for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in EXTENSIONS
    )

def main():
    if not HR_DIR.exists() or not LR_DIR.exists():
        raise FileNotFoundError("HR or LR dataset folder not found.")

    hr_images = get_images(HR_DIR)
    lr_images = get_images(LR_DIR)

    # Verify matching filenames
    if set(hr_images) != set(lr_images):
        raise ValueError("HR and LR image filenames do not match.")

    image_names = hr_images.copy()

    random.seed(SEED)
    random.shuffle(image_names)

    train_count = int(len(image_names) * TRAIN_RATIO)

    train_images = image_names[:train_count]
    val_images = image_names[train_count:]

    split_data = {
        "seed": SEED,
        "train": train_images,
        "validation": val_images
    }

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w") as file:
        json.dump(split_data, file, indent=4)

    print("Dataset split completed!")
    print("Total pairs:", len(image_names))
    print("Training images:", len(train_images))
    print("Validation images:", len(val_images))
    print("Saved:", OUTPUT_FILE)

if __name__ == "__main__":
    main()
