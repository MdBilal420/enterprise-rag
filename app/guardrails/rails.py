import logfire
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails

from app.config import settings
from app.guardrails.colang_rules import YAML_CONTENT, RAIL_INDICATORS, COLANG_CONTENT

_rails: LLMRails | None = None

def initialize_rails():

    """Initialize the Rails instance."""
    global _rails

    with logfire.span("NEMOGUARDRAILS Init"):
        try:
            # Intent matching uses embeddings_only (see YAML). LLM is only a
            # fallback; avoid reasoning models that emit <think> traces.
            guard_llm = ChatGroq(
                api_key=settings.GROQ_API_KEY,
                model="openai/gpt-oss-20b",
                temperature=0.0,
            )

            config = RailsConfig.from_content(
                colang_content=COLANG_CONTENT,
                yaml_content=YAML_CONTENT
            )

            _rails = LLMRails(config, llm=guard_llm)
            logfire.info("NEMOGUARDRAILS: Rails instance initialized")
        except Exception as e:
            _rails = None
            logfire.error(f"NEMOGUARDRAILS: Failed to initialize rails: {e}")
            raise


def guard(message: str) -> tuple[bool, str | None]:
    """Guard the message through the Rails instance."""

    with logfire.span("NEMOGUARDRAILS Guard", message=message[:200]):
        if _rails is None:
            logfire.warning("NEMOGUARDRAILS: Rails not initialized — allowing message through")
            return False, None

        try:
            result = _rails.generate(
                messages=[
                    {"role": "user", "content": message}
                ]
            )

            content = result.get("content") if isinstance(result, dict) else str(result)
            # Drop reasoning traces if a model still emits them
            if "</think>" in content:
                content = content.split("</think>", 1)[-1].strip()

            fired = any(indicator in content for indicator in RAIL_INDICATORS)

            if fired:
                logfire.info(f"NEMOGUARDRAILS: Rail fired — blocking")
                return True, content

            logfire.info(f"NEMOGUARDRAILS: Passed — no rail indicators matched.")
            return False, content
        except Exception as e:
            logfire.error(f"NEMOGUARDRAILS: Guard check failed: {e}")
            return False, None
