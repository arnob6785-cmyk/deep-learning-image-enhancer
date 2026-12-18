from pathlib import Path
import json

from PIL import Image, ImageDraw

HR_DIR = Path("dataset/HR")
LR_DIR = Path("dataset/LR")

SRCNN_DIR = Path("outputs/srcnn")
RESIDUAL_DIR = Path("outputs/residual_srcnn")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

with open("dataset/split.json", "r") as file:
    split = json.load(file)

# Show first 5 validation images
filenames = split["validation"][:5]

labels = [
    "Original HR",
    "Provided LR",
    "SRCNN",
    "Residual SRCNN"
]

folders = [
    HR_DIR,
    LR_DIR,
    SRCNN_DIR,
    RESIDUAL_DIR
]

cell_width = 260
cell_height = 210
header_height = 45

canvas = Image.new(
    "RGB",
    (cell_width * 4, header_height + cell_height * len(filenames)),
    "white"
)

draw = ImageDraw.Draw(canvas)

# Column headings
for col, label in enumerate(labels):
    x = col * cell_width + 10
    draw.text((x, 15), label, fill="black")

for row, filename in enumerate(filenames):

    y = header_height + row * cell_height

    for col, folder in enumerate(folders):

        image_path = folder / filename

        if not image_path.exists():
            raise FileNotFoundError(
                f"Missing image: {image_path}"
            )

        img = Image.open(image_path).convert("RGB")

        img.thumbnail((cell_width - 20, 165))

        x = col * cell_width + (
            cell_width - img.width
        ) // 2

        paste_y = y + 25 + (
            165 - img.height
        ) // 2

        canvas.paste(img, (x, paste_y))

        if col == 0:
            draw.text(
                (10, y + 5),
                filename,
                fill="black"
            )

canvas.save(OUTPUT_DIR / "visual_comparison.png")

print("Visual comparison created!")
print("Images compared:", len(filenames))
print("Saved: outputs/visual_comparison.png")
