from pathlib import Path
import shutil

source = Path(r"C:\Users\DELL\Downloads\Dataset_1")
destination = Path(r"C:\Users\DELL\Documents\CSE445__SRCNN\dataset")

image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

folders = {
    "High res": "HR",
    "Low res": "LR"
}

for source_name, destination_name in folders.items():

    source_folder = source / source_name
    destination_folder = destination / destination_name

    destination_folder.mkdir(parents=True, exist_ok=True)

    images = [
        f for f in source_folder.iterdir()
        if f.is_file() and f.suffix.lower() in image_extensions
    ]

    for image in images:
        shutil.copy2(image, destination_folder / image.name)

    print(f"{destination_name}: {len(images)} images copied.")

print("\nDataset copying completed!")
