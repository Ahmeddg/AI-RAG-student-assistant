from inngest import Inngest # type: ignore
from pydantic import BaseModel
import requests
from ingest_pdf import upsert_chunks
import os

inngest = Inngest(app_id="local-rag")

class PDFIngestEvent(BaseModel):
    pdf_path: str | None = None
    pdf_url: str | None = None

@inngest.create_function(
    id="pdf-ingestion",
    triggers=[{"event": "pdf.ingest.requested"}]
)
async def ingest_pdf_workflow(event, step):
    data = PDFIngestEvent(**event.data)

    if data.pdf_path:
        pdf_file = data.pdf_path
    elif data.pdf_url:
        pdf_file = "/tmp/input.pdf"
        r = requests.get(data.pdf_url)
        with open(pdf_file, "wb") as f:
            f.write(r.content)
    else:
        return {"error": "No pdf_path or pdf_url provided"}

    try:
        upsert_chunks(pdf_file)
    except Exception as e:
        return {"status": "failed", "error": str(e)}

    await step.send_event(
        event="pdf.ingest.completed",
        data={"pdf": pdf_file}
    )
    return {"status": "success", "file": pdf_file}
