import time
import logfire
from flashrank import Ranker, RerankRequest

_ranker = None

def _get_ranker() -> Ranker:
    """
    Get the ranker instance
    """
    global _ranker
    if _ranker is None:
        logfire.info("Initializing FlashRank ranker")
        try:
            _ranker = Ranker(
                cache_dir="/tmp/flashrank"
            )
        except Exception:
            _ranker = Ranker()

    return _ranker


def rerank_documents(query: str, documents: list[str], top_k: int = 5) -> list[str]:
    """
    Rerank the documents based on the query
    """
    if not documents:
        return []

    start_time = time.time()
    logfire.info(f"Reranking {len(documents)} documents for query: {query}")

    try:
        ranker = _get_ranker()
        passages = [
            {"id":i, "text": doc}
            for i, doc in enumerate(documents)
        ]

        request = RerankRequest(
            query=query,
            passages=passages,
        )
        results = ranker.rerank(request)

        reranked_docs = []
        for result in results[:top_k]:
            reranked_docs.append(result['text'])

        duration = time.time() - start_time
        top_score = results[0]['score'] if results else 'N/A'
        logfire.info(f"Reranking completed in {duration:.2f} seconds. Top score: {top_score}")
        return reranked_docs
    except Exception as e:
        logfire.error(f"Error reranking documents: {e}")
        return documents[:top_k]
