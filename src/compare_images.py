from pathlib import Path
from PIL import Image
import numpy as np

hr_folder = Path("dataset/HR")
lr_folder = Path("dataset/LR")

differences = []
identical = 0

for hr_file in sorted(hr_folder.iterdir()):
    lr_file = lr_folder / hr_file.name

    if not lr_file.exists():
        continue

    with Image.open(hr_file) as hr_img:
        hr = np.array(hr_img.convert("RGB"), dtype=np.float32)

    with Image.open(lr_file) as lr_img:
        lr = np.array(lr_img.convert("RGB"), dtype=np.float32)

    if hr.shape != lr.shape:
        print("Dimension mismatch:", hr_file.name)
        continue

    mae = np.mean(np.abs(hr - lr))
    differences.append(mae)

    if np.array_equal(hr, lr):
        identical += 1

print("\nTotal compared:", len(differences))
print("Identical image pairs:", identical)
print("Different image pairs:", len(differences) - identical)

if differences:
    print("Average pixel difference:", round(float(np.mean(differences)), 4))
