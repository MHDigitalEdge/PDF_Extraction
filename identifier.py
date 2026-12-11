from bank_statement import identify_pdf_type
import pandas as pd
pdf_path = r"Z:\Accounting\Bookkeeping\MANJOO ENTERPRISE INC. - Courier Serv\Bookkeeping\Bank\MANJOO ENT. INC. - 2025\Credit Card - 2025  -  PC MC 7068\10. Oct 2025  -  PC MC-7068.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())
print(result.shape)


