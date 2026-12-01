import logfire
import os
from dotenv import load_dotenv

load_dotenv()

logfire.configure(token=os.getenv("LOGFIRE_TOKEN"))


from fastapi import FastAPI, Response
from app.agents.graph import rag_agent

from pydantic import BaseModel
from typing import Optional
from app.guardrails import initialize_rails, guard

app = FastAPI(title="Enterprise RAG API")

@app.on_event("startup")
def startup_event():
    initialize_rails()

class QueryRequest(BaseModel):
    query: str
    thread_id: Optional[str] = None

@app.get("/")
def home():
    return {"message": "Welcome to the Enterprise RAG API"}

@app.get("/graph")
def get_graph_image():
    try:
        png_bytes = rag_agent.get_graph().draw_mermaid_png()
        return Response(content=png_bytes, media_type="image/png")
    except Exception as e:
        return {"error": f"Failed to generate graph image: {str(e)}"}

@app.post("/query")
def query(request: QueryRequest):
    """""
    Query the RAG agent
    """

    query = request.query
    thread_id = request.thread_id

    initial_state = {
        "messages": [{
            "role": "user",
            "content": query
        }],
        "current_query": query,
        "documents": [],
        "plan": ["Start"],
        "status": "Initializing Graph..."
    }

    config = {"configurable": {"thread_id": thread_id}}

    try:

        rails_fired, rails_content = guard(query)

        if rails_fired:
            logfire.info(f"Rails fired: Blocked query")
            return {
                "question": query,
                "answer": rails_content,
                "thought_process": ["Intent: Guardrails Failed", "Retrieval: Skipped"],
                "status": "Rails",
                "sources": []
            }


        final_output = rag_agent.invoke(initial_state, config)

        return {
            "question": query,
            "answer": final_output.get("final_answer"),
            "thought_process": final_output.get("plan"),
            "status": final_output.get("status"),
            "sources": final_output.get("documents",[])
        }
    except Exception as e:
        logfire.error(f"Failed to query the RAG agent: {str(e)}")
        return {
            "question": query,
            "error": f"Failed to query the RAG agent: {str(e)}"
        }
