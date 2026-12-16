import os
import sys
import uuid
import json
import logfire

from qdrant_client import QdrantClient
from qdrant_client.http import models

from app.config import settings

from app.services.retrieval.embeddings import get_embedding_dim, embed_texts

from app.ingestion.chunking.splitter import chunk_text
from app.ingestion.loaders.pdf import parse_pdf
from app.ingestion.loaders.text import parse_text
from app.ingestion.loaders.office import parse_office
from app.ingestion.loaders.html import parse_html


_logfire_base_url = settings.LOGFIRE_BASE_URL
if not _logfire_base_url and settings.LOGFIRE_TOKEN:
    if settings.LOGFIRE_TOKEN.startswith("pylf_v2_eu_"):
        _logfire_base_url = "https://logfire-eu.pydantic.dev"

if settings.LOGFIRE_TOKEN:
    logfire.configure(
        token=settings.LOGFIRE_TOKEN,
        service_name="enterprise-ingestion-service",
        advanced=logfire.AdvancedOptions(base_url=_logfire_base_url) if _logfire_base_url else None,
    )

PROCESSED_DATA_DIR = "processed_data"
qdrant_client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY,
)


def save_processed_locally(data:dict, source_type:str, filename:str) -> str:
    """Save processed data locally."""
    folder = os.path.join(PROCESSED_DATA_DIR, source_type)
    os.makedirs(folder, exist_ok=True)
    file_path = os.path.join(folder, f"{filename}.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return file_path


def process_file(file_path:str, filename:str, source_type:str):
    """Parse -> chuk -> save locally -> embed -> index in qdrant"""
    with logfire.span(f"Processing file {filename}"):
        try:
            # Extract content from file
            ext = filename.lower().rsplit(".", 1)[-1]
            if ext == "pdf":
                content = parse_pdf(file_path)
            elif ext == "txt":
                content = parse_text(file_path)
            elif ext in ("html", "htm", "xhtml"):
                content = parse_html(file_path)
            elif ext in ("docx", "doc", "pptx", "ppt"):
                content = parse_office(file_path)
            else:
                logfire.warning(f"Unsupported file extension: {ext}, skipping file")
                return

            if not content or not content.strip():
                logfire.warning(f"Empty content for file {filename}, skipping file")
                return
            
            # Chunk content into smaller chunks
            chunks = chunk_text(content)
            if not chunks:
                logfire.warning(f"No chunks generated for file {filename}, skipping file")
                return

            # Save chunks locally
            processed_data = {
                "filename": filename,
                "source_type": source_type,
                "chunks": chunks,
            }
            local_path = save_processed_locally(processed_data, source_type, filename)
            logfire.info(f"Saved processed data to {local_path}")

            # Embed chunks and index in qdrant
            with logfire.span(f"Vectorizing and indexing chunks"):
                embeddings = embed_texts(chunks)
                points = [
                    models.PointStruct(
                        id=str(uuid.uuid4()),
                        vector=vector,
                        payload={"text": chunk, "source":filename, "source_type":source_type},
                    )
                    for chunk, vector in zip(chunks, embeddings)
                ]
                qdrant_client.upsert(
                    collection_name=settings.QDRANT_COLLECTION,
                    points=points,
                )
                logfire.info(f"Indexed {len(points)} chunks in qdrant")
            logfire.info(f"Processed file {filename} successfully")
        except Exception as e:
            logfire.error(f"Error processing file {filename}: {e}")
            return




def process_directory(dir_path:str, source_type:str):
    """Process a directory of documents."""
    with logfire.span(f"Processing directory {dir_path}"):
        files = [f for f in os.listdir(dir_path) if os.path.isfile(os.path.join(dir_path, f))]
        logfire.info(f"Found {len(files)} files in {dir_path}")
        for filename in files:
            process_file(os.path.join(dir_path, filename), filename, source_type)


def run_universal_ingestion(base_dir:str, explicit_source_type:str=None, wipe:bool=False):
    """
    Scan base directory for all files and subdirectories, process each file or directory recursively.
    """
    with logfire.span(f"Running universal ingestion", base_directory=base_dir):
        # Wipe collection if requested
        if wipe:
            with logfire.span("Wiping Collection"):
                if qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
                    qdrant_client.delete_collection(settings.QDRANT_COLLECTION)
                    logfire.info(f"Collection {settings.QDRANT_COLLECTION} wiped")

        # Recreate collection
        if not qdrant_client.collection_exists(settings.QDRANT_COLLECTION):
            dimension = get_embedding_dim()
            qdrant_client.create_collection(
                collection_name=settings.QDRANT_COLLECTION,
                vectors_config=models.VectorParams(
                    size=dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            logfire.info(
                f"Collection {settings.QDRANT_COLLECTION} created with dimension {dimension}"
            )

        subdirs = [
            d for d in os.listdir(base_dir)
            if os.path.isdir(os.path.join(base_dir, d))
        ]

        if not subdirs:
            if explicit_source_type:
                source_type = explicit_source_type
            else:
                base_name = os.path.basename(os.path.normpath(base_dir)).lower()
                source_type = (
                    "true" if "true" in base_name
                    else "noisy" if "noisy" in base_name
                    else "general"
                )
            logfire.info(f"No subdirectories found in {base_dir}, using source type {source_type}")
            process_directory(base_dir, source_type)
        else:
            for subdir in subdirs:
                source_type = (
                    "true" if "true" in subdir.lower()
                    else "noisy" if "noisy" in subdir.lower()
                    else subdir
                )
                process_directory(os.path.join(base_dir, subdir), source_type)


if __name__ == "__main__":


    wipe_requested = "--wipe" in sys.argv
    clean_args = [arg for arg in sys.argv if arg not in ["--wipe"]]

    target_dir = clean_args[1] if len(clean_args) > 1 else "DATA"
    explicit_type = clean_args[2] if len(clean_args) > 2 else None

    if not os.path.exists(target_dir):
        logfire.error(f"Directory {target_dir} does not exist")
        sys.exit(1)

    try:
        run_universal_ingestion(target_dir, explicit_source_type=explicit_type, wipe=wipe_requested)
    except Exception as e:
        logfire.error(f"Error during ingestion: {e}")
        sys.exit(1)

    logfire.info(f"Ingestion completed successfully")