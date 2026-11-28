from pathlib import Path
import pypdfium2 as pdfium

root = Path(__file__).resolve().parent
source = root / "source_materials" / "Архитектура бизнеса в высокотехнологичных отраслях 1-8 (В.А. Оганян).pdf"
out = root / "analysis" / "pdf_pages"
out.mkdir(parents=True, exist_ok=True)
pdf = pdfium.PdfDocument(source)
for number in (1, 4, 111, 113):
    page = pdf[number - 1]
    image = page.render(scale=1.5).to_pil()
    target = out / f"page-{number}.png"
    image.save(target, optimize=True)
    print(target, target.stat().st_size, image.size)
