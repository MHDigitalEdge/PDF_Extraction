import pymupdf as fitz

pdf_path = r"C:\Users\farha\OneDrive\Desktop\python project\pdf_work\RBC.pdf"

doc = fitz.open(pdf_path)

for page_number, page in enumerate(doc, start=1):

    text = page.get_text("text")

    print(f"\n{'=' * 80}")
    print(f"PAGE {page_number}")
    print(f"{'=' * 80}\n")

    print(text)

doc.close()