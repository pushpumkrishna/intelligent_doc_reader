"""
Query Rewriter
Converts follow-up questions into standalone questions.
"""

import logging
import re
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama
from backend.utils.constants import FOLLOW_UP_WORDS
from backend.utils.logger import setup_logger
from backend.utils.prompts import rewriting_prompt

setup_logger()
logger = logging.getLogger(__name__)

# ==========================================================
# Detect Follow-up Query
# ==========================================================


def needs_rewriting(
    question: str,
    conversation_history=None,
) -> bool:
    """
    Returns True if the question appears to be a follow-up.
    """

    if not conversation_history:
        return False

    words = re.findall(
        r"\b\w+\b",
        question.lower(),
    )

    return any(
        word in FOLLOW_UP_WORDS
        for word in words
    )


# ==========================================================
# Rewrite Query
# ==========================================================

def rewrite_query(
    question: str,
    conversation_history=None,
) -> str:

    logger.info("Entered rewrite_query().")

    if not needs_rewriting(
        question,
        conversation_history,
    ):

        logger.info(
            "Standalone query. No rewrite needed."
        )

        return question

    # ------------------------------------------------------
    # Collect previous user questions
    # ------------------------------------------------------

    user_history = [
        message["content"]
        for message in conversation_history
        if message["role"] == "user"
    ]

    history = "\n".join(user_history)

    try:
        llm = ChatOllama(model="llama3.2", base_url="http://localhost:11434")
        rewritten = llm.invoke([HumanMessage(content=rewriting_prompt.format(history, question).strip())]).content

        if not rewritten:
            return question

        logger.info(
            f"Rewritten Query: {rewritten}"
        )

        return rewritten

    except Exception:

        logger.exception(
            "Query rewriting failed."
        )

        return question