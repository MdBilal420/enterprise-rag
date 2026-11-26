import logfire
from pypdf import PdfReader

def parse_pdf(file_path: str):
    """
    Parses PDF content using PyPDF.
    Cleans scripts, styles, and extracts readable text for RAG.
    """
    with logfire.span("📄 PDF Parsing", filename=file_path):
        try:
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)
            logfire.info(f"📄 PDF Parsing: {file_path} - Total Pages: {total_pages}")
            
            text_parts = []
            blank_pages = 0

            for i, page in enumerate(reader.pages):
                text = page.extract_text() or ""
                if text.strip():
                    text_parts.append(text)
                else:
                    blank_pages.append(i + 1)

            if blank_pages:
                logfire.warning(f"❌ Blank Pages Found: {blank_pages} - retrying with pdfplumber")
                try:
                    import pdfplumber
                    with pdfplumber.open(file_path) as pdf:
                        for i, page in enumerate(pdf.pages):
                            text = page.extract_text() or ""
                            if text.strip():
                                text_parts.append(text)
                            else:
                                blank_pages.append(i + 1)
                except Exception as e:
                    logfire.error(f"❌ PDF Plumber Parse Failed: {e}")
                    
            full_text = "\n".join(text_parts)
            if not full_text.strip():
                logfire.warning(f"❌ No text found in {file_path}")
            else:
                logfire.info(f"✅ PDF Parsed Successfully: {file_path}")
            return full_text
            
        except Exception as e:
            logfire.error(f"❌ PDF Parse Failed: {e}")
            raise e