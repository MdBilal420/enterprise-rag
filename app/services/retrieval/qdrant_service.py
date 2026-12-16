import logfire
from tenacity import retry, stop_after_attempt, wait_exponential, before_sleep_log
from qdrant_client import QdrantClient
from qdrant_client.http import models
from app.config import settings
from app.services.retrieval.embeddings import embed_query

client = QdrantClient(
    url=settings.QDRANT_URL,
    api_key=settings.QDRANT_API_KEY
)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=5),
    reraise=True,
    before_sleep=before_sleep_log(logfire,"WARNING")
)
def _search_enterprise_knowledge(query: str, limit: int = 5):
    """
    Search the enterprise knowledge base for the most relevant documents
    query_points interface with Qdrant API
    """

    try:
        query_vector = embed_query(query)
        response = client.query_points(
            collection_name=settings.QDRANT_COLLECTION,
            query=query_vector,
            limit=limit,
            with_payload=True
        )

        results = []
        for point in response.points:
            results.append({
                "content": point.payload.get("text", ""),
                "score": point.score,
                "source": point.payload.get("source", "Unknown"),
            })

        logfire.info(f"Retrieved {len(results)} documents")
        return results
    except Exception as e:
        logfire.error(f"Error searching enterprise knowledge base: {e}")
        return []

def search_enterprise_knowledge(query: str, limit: int = 5):
    """
    Search the enterprise knowledge base for the most relevant documents
    """
    try:
        return _search_enterprise_knowledge(query, limit)
    except Exception as e:
        logfire.error(f"Qdrant search failed after retries. Error: {e}")
        return []