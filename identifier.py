from bank_statement import identify_pdf_type
import pandas as pd
pdf_path = r"Z:\Accounting\Bookkeeping\MANJOO ENTERPRISE INC. - Courier Serv\Bookkeeping\Bank\MANJOO ENT. INC. - 2026\Personal - 2026  -  TD 8846\10. Oct 2026  -  Personal TD 8846.pdf"
result = identify_pdf_type(pdf_path)

print(result.to_string())
print(result.shape)


