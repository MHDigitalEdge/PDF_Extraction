from bank_statement import identify_pdf_type

pdf_path = r"C:\Users\farha\OneDrive\Desktop\python project\pdf_work\Credit Cards\01. Jan 2022  -  Capital MC-3990.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())
print(result.shape)

