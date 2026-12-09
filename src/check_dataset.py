from pathlib import Path

dataset = Path("dataset")

hr_folder = dataset / "HR"
lr_folder = dataset / "LR"

hr_images = {f.name for f in hr_folder.iterdir() if f.is_file()}
lr_images = {f.name for f in lr_folder.iterdir() if f.is_file()}

print("HR images:", len(hr_images))
print("LR images:", len(lr_images))

print("Matching filenames:", len(hr_images & lr_images))

print("Missing LR pairs:", len(hr_images - lr_images))
print("Missing HR pairs:", len(lr_images - hr_images))

if hr_images == lr_images:
    print("\nSUCCESS: All image pairs match!")
else:
    print("\nWARNING: Some image pairs do not match.")
