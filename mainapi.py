import json
import os

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from bank_statement import identify_pdf_type


app = FastAPI(
    title="Bank Statement PDF API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
class PDFRequest(BaseModel):
    pdf_path: str


@app.get("/")
def home():
    return {
        "message": "Bank Statement API is running"
    }


@app.post("/identify-pdf")
def identify_pdf(request: PDFRequest):

    pdf_path = os.path.abspath(request.pdf_path)

    # Validate PDF
    if not os.path.isfile(pdf_path):
        raise HTTPException(
            status_code=404,
            detail="PDF file not found"
        )

    if not pdf_path.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=400,
            detail="Only PDF files are supported"
        )

    try:

        # Identify and extract PDF
        df = identify_pdf_type(pdf_path)

        if not isinstance(df, pd.DataFrame):
            raise ValueError(
                "identify_pdf_type did not return a DataFrame"
            )

        # Convert DataFrame to clean JSON
        data = json.loads(
            df.to_json(
                orient="records",
                date_format="iso",
                force_ascii=False
            )
        )

        return JSONResponse(
            content={
                "success": True,
                "total_rows": len(df),
                "columns": df.columns.tolist(),
                "data": data
            }
        )

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
