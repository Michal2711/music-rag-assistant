from langchain_openai import ChatOpenAI
from config import settings


def get_llm() -> ChatOpenAI:
    """The model used by the agent and by the evaluation judge."""
    return ChatOpenAI(
        api_key=settings.OPENAI_API_KEY,
        model=settings.LLM_MODEL,
        # Chat Completions allows tools and temperature only without reasoning.
        reasoning_effort="none",
        temperature=0
    )
