from bank_statement import identify_pdf_type
import pandas as pd
pdf_path = r"D:\Github\PDF_Extraction\data\03. Mar 2026  -  Personal TD 8846.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())
print(result.shape)


