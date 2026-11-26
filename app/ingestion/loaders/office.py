import logfire
from unstructured.partition.auto import partition


def parse_office(file_path: str):
    """
    Parses Office content using Unstructured.
    Cleans scripts, styles, and extracts readable text for RAG.
    """
    with logfire.span("📄 Office Document Parsing", filename=file_path):
        try:
            elements = partition(filename=file_path)
            text = "\n".join(str(element) for element in elements)
            
            if not text.strip():
                logfire.warning(f"❌ No text found in {file_path}")
            else:
                logfire.info(f"✅ Office Document Parsed Successfully: {file_path}")
            
            return text

        except Exception as e:
            logfire.error(f"❌ Office Parse Failed: {e}")
            raise e