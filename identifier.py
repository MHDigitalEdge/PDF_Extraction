from bank_statement import identify_pdf_type
import pandas as pd
pdf_path = r"D:\Github\PDF_Extraction\Ppzjvg.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())
print(result.shape)
# result.to_excel("output.xlsx", index=False)

