import pymupdf as fitz

pdf_path = r"Z:\Accounting\Bookkeeping\MANJOO ENTERPRISE INC. - Courier Serv\Bookkeeping\Bank\MANJOO ENT. INC. - 2025\Credit Card - 2025  -  PC MC 7068\08. Aug 2025  -  PC MC-7068.pdf"

doc = fitz.open(pdf_path)

page = doc[0]          # pehla page (index 0)
text = page.get_text("text")

print(f"\n{'=' * 80}")
print("PAGE 1")
print(f"{'=' * 80}\n")

print(text)

doc.close()