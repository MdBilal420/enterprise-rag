import logfire
from app.agents.state import AgentState, without_nul
from app.services.retrieval.ranking_service import rerank_documents
from app.services.retrieval.qdrant_service import search_enterprise_knowledge

def retrieve_node(state: AgentState):
    """
    Retrieve the most relevant documents from the vector database
    """
    query = state["current_query"]
    
    with logfire.span("Knowledge Retrieval"):
        logfire.info(f"Retrieving documents for query: {query}")
        raw_results = search_enterprise_knowledge(query, limit=5)
        logfire.info(f"Retrieved {len(raw_results)} documents from vector database")

        doc_contents = [result["content"] for result in raw_results]

        with logfire.span("Reranking"):
            reranked_contents = rerank_documents(query, doc_contents, top_k=5)
            logfire.info(f"Reranked {len(reranked_contents)} documents")
        
        formatted_docs = [f"CONTENT: {without_nul(doc)}" for doc in reranked_contents]

    return {
        "documents": formatted_docs,
        "status": "Documents retrieved and reranked successfully",
        "plan": state["plan"] + ["CONTEXT_RETRIEVAL"]
    }