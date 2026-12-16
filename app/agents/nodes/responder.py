from app.agents.state import AgentState, without_nul
from app.config import settings
from langchain_groq import ChatGroq
import logfire


llm = ChatGroq(
    model=settings.GROQ_MODEL,
    api_key=settings.GROQ_API_KEY,
)

def generate_node(state: AgentState):

    query = state["current_query"]
    history = ""
    for message in state["messages"][:-1]:
        role = "User" if message["role"] == "user" else "Assistant"
        history += f"{role}: {message['content']}\n"

    user_message = state["messages"][-1]["content"] if state["messages"] else ""

    if query == "CONVERSATIONAL":
        logfire.info("Handling conversationally (using memory)...")
        prompt = f"""
        You are a friendly and helpful Enterprise AI Assistant.
        Answer the user's latest message using the CONVERSATION HISTORY below.

        CONVERSATION HISTORY:
        {history}

        LATEST MESSAGE:
        "{user_message}"
        """
    else:
        logfire.info(f"Generating Technical RAG response")
        max_content_chars = 20000
        full_context = ""

        for doc in state["documents"]:
            if len(full_context) + len(doc) < max_content_chars:
                full_context += doc + "\n\n"
            else:
                logfire.warning("Context truncated to fit Groq token limit")
                break

        prompt = f"""
        You are a Senior Technical Architect.
        Answer the question using the TECHNICAL CONTEXT provided.


        CONVERSATION HISTORY:
        {history}

        USER MESSAGE:
        "{user_message}"

        TECHNICAL CONTEXT:
        {full_context}
        """

    with logfire.span("LLM_Generation Responder"):
        try:
            response = without_nul(llm.invoke(prompt).content)
            logfire.info(f"Response: {response}")

            return {
                "final_answer": response,
                "status": "Response generated successfully",
                "plan": state["plan"],
                "messages": [{
                    "role": "assistant",
                    "content": response
                }]
            }
        except Exception as e:
            logfire.error(f"Error generating response: {e}")
            return {
                "final_answer": "Sorry, I'm having trouble answering that question. Please try again.",
                "status": "Error generating response",
                "plan": state["plan"],
                "messages": [{
                    "role": "assistant",
                    "content": "Sorry, I'm having trouble answering that question. Please try again."
                }]
            }