import time
import requests

import logfire
from tenacity import retry, stop_after_attempt, wait_exponential, before_sleep_log

from app.config import settings

_JINA_RERANK_URL = "https://api.jina.ai/v1/rerank"
_JINA_RERANK_MODEL = "jina-reranker-v3"

_ranker = None

class _JinaReranker:
    
    def rerank(self, query: str, documents: list[str], top_k: int = 5) -> list[str]:
        """
        Rerank the documents based on the query
        """
        
        response = requests.post(
            _JINA_RERANK_URL,
            headers={
                "Authorization": f"Bearer {settings.JINA_API_KEY}",
                "Content-Type": "application/json"
            },
            json={
                "model": _JINA_RERANK_MODEL,
                "query": query,
                "documents": documents,
                "top_k": top_k,
                "return_documents": True
            },
            timeout=60
        )
        response.raise_for_status()
        payload = response.json()

        results = payload.get('results',[])

        reranked_docs = []
        for res in results[:top_k]:
            doc_text = res.get("document")
            if isinstance(doc_text, dict):
                doc_text = doc_text.get("text")
            if not doc_text:
                index = res.get("index")
                if index is not None and 0 <= index < len(documents):
                    doc_text = documents[index]
            if isinstance(doc_text, str) and doc_text:
                reranked_docs.append(doc_text)

        return reranked_docs


def _get_ranker() -> _JinaReranker:
    """
    Get the ranker instance
    """
    global _ranker
    if _ranker is None:
        logfire.info("Initializing Jina Reranker")
        try:
            _ranker = _JinaReranker()
        except Exception as e:
            logfire.error(f"Failed to initialize Jina Reranker: {e}")
            raise e
    return _ranker


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire, "warning"),
)
def _rerank(query: str, documents: list[str], top_k: int = 5) -> list[str]:
    """
    Rerank the documents based on the query
    """
    ranker = _get_ranker()
    return ranker.rerank(query, documents, top_k)


def rerank_documents(query: str, documents: list[str], top_k: int = 5) -> list[str]:
    """
    Rerank the documents based on the query
    """
    if not documents:
        return []

    if not settings.JINA_API_KEY:
        logfire.warning("JINA_API_KEY is not set. Using fallback reranking.")
        return documents[:top_k]

    start_time = time.time()
    logfire.info(f"Reranking {len(documents)} documents for query: {query}")
    try:
        results = _rerank(query, documents, top_k)
        logfire.info(f"Reranking results: {results[0]}")
        duration = time.time() - start_time
        logfire.info(f"Reranking completed in {duration:.2f} seconds.")
        return results
    except Exception as e:
        logfire.error(f"Reranking failed after retries. Error: {e}")
        return documents[:top_k]