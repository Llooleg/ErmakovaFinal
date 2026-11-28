from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
source = root / "AgentGate_Pitch-screenshots-v1"
out = root / "analysis" / "contact_sheets"
out.mkdir(parents=True, exist_ok=True)
files = sorted(source.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
for sheet_index, start in enumerate(range(0, len(files), 9), 1):
    group = files[start:start + 9]
    canvas = Image.new("RGB", (1440, 870), "white")
    draw = ImageDraw.Draw(canvas)
    for index, path in enumerate(group):
        image = Image.open(path).convert("RGB")
        image.thumbnail((470, 264))
        x = (index % 3) * 480 + 5
        y = (index // 3) * 290 + 24
        canvas.paste(image, (x, y))
        draw.text((x, y - 18), f"Slide {start + index + 1}", fill="black")
    target = out / f"sheet-{sheet_index}.jpg"
    canvas.save(target, quality=88, optimize=True)
    print(target, target.stat().st_size)
