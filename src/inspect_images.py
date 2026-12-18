from pathlib import Path
from PIL import Image

for folder in ["HR", "LR"]:
    path = Path("dataset") / folder
    print(f"\n--- {folder} ---")

    for file in sorted(path.iterdir())[:5]:
        try:
            with Image.open(file) as img:
                print(
                    file.name,
                    "| Size:", img.size,
                    "| Format:", img.format,
                    "| Mode:", img.mode
                )
        except Exception as e:
            print(file.name, "ERROR:", e)