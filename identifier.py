from bank_statement import identify_pdf_type

pdf_path = r"C:\Users\farha\OneDrive\Desktop\python project\pdf_work\scotia.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())

