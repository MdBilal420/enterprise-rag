from typing import List

import logfire

DEFAULT_CHUNK_SIZE = 1000


def _hard_split(text: str, chunk_size: int) -> list[str]:
    """Split a single block into pieces that each stay within chunk_size."""
    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        if end < length:
            split_at = text.rfind(" ", start + 1, end)
            if split_at > start:
                end = split_at
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end <= start:
            end = start + 1
        start = end
        while start < length and text[start].isspace():
            start += 1
    return pieces


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE) -> List[str]:
    """Chunk text into smaller chunks. Every chunk is at most chunk_size characters."""
    with logfire.span("Chunking text"):
        if not text.strip():
            return []
        paragraphs = text.split("\n\n")
        chunks: list[str] = []
        current_chunk = ""

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            if len(paragraph) > chunk_size:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                chunks.extend(_hard_split(paragraph, chunk_size))
                continue
            if len(current_chunk) + len(paragraph) + 2 <= chunk_size:
                current_chunk += paragraph + "\n\n"
            else:
                if current_chunk.strip():
                    chunks.append(current_chunk.strip())
                current_chunk = paragraph + "\n\n"

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        valid_chunks = [chunk for chunk in chunks if chunk.strip()]
        logfire.info(f"Chunked text into {len(valid_chunks)} chunks")
        return valid_chunks
