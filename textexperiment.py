import pymupdf as fitz

pdf_path = r"D:\Github\PDF_Extraction\data\03. Mar 2026  -  Personal TD 8846.pdf"

doc = fitz.open(pdf_path)

page = doc[0]          # pehla page (index 0)
text = page.get_text("text")

print(f"\n{'=' * 80}")
print("PAGE 1")
print(f"{'=' * 80}\n")

print(text)

doc.close()