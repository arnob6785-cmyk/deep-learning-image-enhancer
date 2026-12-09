from pathlib import Path
from PIL import Image, ImageDraw

hr_folder = Path("dataset/HR")
lr_folder = Path("dataset/LR")

output_folder = Path("outputs")
output_folder.mkdir(exist_ok=True)

files = sorted(hr_folder.glob("*.jpg"))[:5]

canvas = Image.new("RGB", (1200, len(files) * 250), "white")
draw = ImageDraw.Draw(canvas)

for i, file in enumerate(files):
    hr = Image.open(file).convert("RGB")
    lr = Image.open(lr_folder / file.name).convert("RGB")

    hr.thumbnail((500, 210))
    lr.thumbnail((500, 210))

    y = i * 250

    canvas.paste(hr, (10, y + 30))
    canvas.paste(lr, (620, y + 30))

    draw.text((10, y + 5), f"HR: {file.name}", fill="black")
    draw.text((620, y + 5), f"LR: {file.name}", fill="black")

canvas.save(output_folder / "comparison.jpg")

print("Saved: outputs/comparison.jpg")
