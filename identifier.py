from bank_statement import identify_pdf_type

pdf_path = r"D:\Github\PDF_Extraction\NOQIrH.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())
print(result.shape)

