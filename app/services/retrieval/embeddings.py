import time
import logfire

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768

_active_model = None
_model_type: str | None = None # "gemini" or "fallback"


def _probe_gemini():
    """Probe Gemini for suitability."""
    try:
        model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            api_key=settings.GEMINI_API_KEY,
        )
        model.embed_query("This is a test query")
        logfire.info("Gemini probe successful")
        return model
    except Exception as e:
        logfire.error(f"Gemini probe failed: {e}")
        return False
    
def _load_fallback():
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading fallback model")
    model = SentenceTransformer("all-mpnet-base-v2")
    logfire.info("Fallback model loaded")
    return model

def _init():
    """Initialize the embeddings model."""
    global _active_model, _model_type
    if _active_model is not None:
        return

    gemini = _probe_gemini()
    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


def get_embedding_dim() -> int:
    """Get the dimension of the active embeddings model."""
    _init()
    return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    """Embed a batch of documents using the active embeddings model."""
    
    if _model_type == "gemini":
        for attempt in range(4):
            try:
                return _active_model.embed_documents(batch)
            except Exception as e:
                err = str(e).lower()
                is_rate_limit = any(x in err for x in ["429","rate", "quota", "resource_exhausted"])
                if is_rate_limit and attempt < 3:
                    wait = 2 ** attempt
                    logfire.warning(f"Rate limit exceeded, waiting {wait} seconds and retrying...")
                    time.sleep(wait)
                else:
                    logfire.error(f"Failed to embed batch after 4 attempts: {e}")
                    raise e
        raise RuntimeError("Failed to embed batch after 4 attempts")
    else:
        return _active_model.encode(batch, show_progress_bar=False).tolist()

def embed_query(query: str) -> list[float]:
    """Embed a query using the active embeddings model."""
    _init()
    if _model_type == "gemini":
       return _active_model.embed_query(query)
    return _active_model.encode(query)[0].tolist()

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the active embeddings model."""
    _init()
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        with logfire.span(f"Embedding batch {i//BATCH_SIZE + 1} of {len(texts)//BATCH_SIZE}"):
            embeddings = _embed_batch(batch)
            all_embeddings.extend(embeddings)
    return all_embeddings
