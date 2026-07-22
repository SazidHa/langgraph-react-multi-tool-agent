import os

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


def get_model() -> ChatOpenAI:
    """Return a configured OpenAI chat model."""
    load_dotenv()
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to your .env file.")

    return ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        temperature=0,
        max_retries=3,
        timeout=60,
    )
