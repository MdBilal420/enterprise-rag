from app.config import settings

import logfire
import requests
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential, before_sleep_log

BATCH_SIZE = 64
_EMBEDDING_DIM=1024
_JINA_EMBEDDING_URL = "https://api.jina.ai/v1/embeddings"
_JINA_MODEL = "jina-embeddings-v3"

_jina_ready = False


def _probe_jina_api() -> bool:
    """Probe Jina API for suitability."""

    if not settings.JINA_API_KEY:
        logfire.info("JINA_API_KEY is not set")
        return False

    try:
        response = requests.post(
            _JINA_EMBEDDING_URL,
            headers={
                "Authorization": f"Bearer {settings.JINA_API_KEY}",
                "Content-Type": "application/json"
                },
            json={
                "model": _JINA_MODEL,
                "task": "retrieval.query",
                "normalized": True,
                "input": "probe"
                },
            timeout=30
        )
        response.raise_for_status()
        payload = response.json()
        if not payload.get('data'):
            raise RuntimeError("Jina API probe failed: No data returned")
        logfire.info("Jina API probe successful")
        return True
    except Exception as e:
        logfire.error(f"Jina API probe failed: {e}")
        return False
    

def _init():
    """Confirm the Jina embeddings API is usable. There is no local fallback model."""
    global _jina_ready
    if _jina_ready:
        return
    if not _probe_jina_api():
        raise RuntimeError(
            "Jina embeddings API is unavailable. Set JINA_API_KEY and confirm the API is reachable."
        )
    _jina_ready = True

def get_embedding_dim() -> int:
    """Get the dimension of the active embeddings model."""
    _init()
    return _EMBEDDING_DIM

def _retryable_jina_error(exc: BaseException) -> bool:
    """Retry rate limits and transport failures. A 400 will not succeed on retry."""
    if isinstance(exc, requests.HTTPError) and exc.response is not None:
        status = exc.response.status_code
        return status == 429 or status >= 500
    return isinstance(exc, (requests.Timeout, requests.ConnectionError))


# Jina API embedding functions
@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    retry=retry_if_exception(_retryable_jina_error),
    before_sleep=before_sleep_log(logfire,"WARNING")
)
def _embed_jina_batch(texts: list[str], task:str) -> list[list[float]]:
    """Embed a batch of documents using the Jina API model."""
    response = requests.post(
        _JINA_EMBEDDING_URL,
        headers={
            "Authorization": f"Bearer {settings.JINA_API_KEY}",
            "Content-Type": "application/json"
            },
        json={
            "model": _JINA_MODEL,
            "task": task,
            "normalized": True,
            "input": texts
            },
        timeout=60
    )
    if not response.ok:
        detail = (response.text or "").strip().replace("\n", " ")[:500]
        raise requests.HTTPError(
            f"{response.status_code} Error from Jina embeddings: {detail}",
            response=response,
        )
    payload = response.json()

    results = payload.get('data',[])
    results_sorted = sorted(results, key=lambda x: x.get('index',0))
    embeddings = [result['embedding'] for result in results_sorted]
    return embeddings

def _embed_jina(texts: list[str], task:str) -> list[list[float]]:
    """Embed texts in batches of BATCH_SIZE."""
    all_embeddings = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i:i+BATCH_SIZE]
        with logfire.span("Jina API embedding batch",start=i, size=len(batch)):
            embeddings = _embed_jina_batch(batch, task)
            all_embeddings.extend(embeddings)
    return all_embeddings

def _embed(texts: list[str], task:str) -> list[list[float]]:
    """Embed texts with the Jina API."""
    _init()
    return _embed_jina(texts, task)
    
def embed_query(query: str) -> list[float]:
    """Embed a query using the active model."""
    return _embed([query], task="retrieval.query")[0]

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the active model."""
    return _embed(texts, task="retrieval.passage")