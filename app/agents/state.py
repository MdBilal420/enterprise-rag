from typing import TypedDict, List, Annotated
import operator


def without_nul(text: str) -> str:
    """Drop NUL bytes. Postgres text columns reject them when the checkpointer saves state."""
    return text.replace("\x00", "")


class AgentState(TypedDict):
    messages: Annotated[List[dict], operator.add]
    current_query: str
    documents: List[str]
    plan: List[str]
    status: str
    final_answer: str