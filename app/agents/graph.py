import logfire

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.base import BaseCheckpointSaver

from app.agents.state import AgentState
from app.agents.nodes.planner import planner_node
from app.agents.nodes.retriever import retrieve_node
from app.agents.nodes.responder import generate_node

from app.config import settings


def create_checkpointer() -> BaseCheckpointSaver:
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg_pool import ConnectionPool

        pool = ConnectionPool(
            conninfo=settings.postgres_uri,
            max_size=20,
            open=True,
            timeout=10,
            num_workers=3,
            check=ConnectionPool.check_connection,
            max_idle=240
        )

        pool.open()
        conn = pool.getconn()
        pool.putconn(conn)

        try:
            with PostgresSaver.from_conn_string(settings.postgres_uri) as saver:
                saver.setup()
        except Exception as e:
            logfire.error(f"Error setting up PostgresSaver: {e}")
            pool.close()
            return MemorySaver()
        checkpointer = PostgresSaver(pool)
        logfire.info("PostgresSaver checkpointer created successfully")
        return checkpointer
    except Exception as e:
        logfire.error(f"Error creating checkpointer: {e}")
        return MemorySaver()


def build_graph(checkpointer: BaseCheckpointSaver | None = None) -> StateGraph:
    if checkpointer is None:
        checkpointer = create_checkpointer()

    workflow = StateGraph(AgentState)

    workflow.add_node("planner", planner_node)
    workflow.add_node("retriever", retrieve_node)
    workflow.add_node("responder", generate_node)

    def route_planner(state: AgentState):
        """
        Route the planner node based on the state
        """
        if state["current_query"] == "CONVERSATIONAL":
            return "responder"
        return "retriever"

    workflow.set_entry_point("planner")
    
    workflow.add_conditional_edges("planner", route_planner,{
        "retriever": "retriever",
        "responder": "responder"
    })

    workflow.add_edge("retriever", "responder")
    workflow.add_edge("responder", END)
    return workflow.compile(checkpointer=checkpointer)