import logging
from enum import Enum
from backend.llm.query_rewriter import rewrite_query
from backend.memory.memory import ConversationMemory
from backend.retrievers.hybrid_retriever import hybrid_retriever
from backend.utils.constants import *
from config import TOP_K
from backend.llm.generator import generate_answer
from backend.utils.logger import setup_logger


class QueryType(Enum):
    DOCUMENT = "document"
    MEMORY = "memory"
    CHAT = "chat"


class DocumentRetrievalPipeline:

    def __init__(self):

        setup_logger()

        self.logger = logging.getLogger(__name__)

        self.memory = ConversationMemory(
            max_history=5
        )

    # ======================================================
    # Main Pipeline
    # ======================================================

    def run_pipeline(self, query: str) -> dict:

        query = self.validate_query(query)

        query_type = self.identify_query_type(query)

        rewritten_query = self.prepare_query(
            query=query,
            query_type=query_type,
        )

        retrieved_chunks = self.retrieve_documents(
            query=rewritten_query,
            query_type=query_type,
        )

        result = self.generate_response(
            query=rewritten_query,
            retrieved_chunks=retrieved_chunks,
            query_type=query_type,
        )

        self.update_memory(
            original_query=query,
            result=result,
        )

        return result

    # ======================================================
    # Validate Query
    # ======================================================

    def validate_query(self, query: str) -> str:

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string."
            )

        query = query.strip()

        if not query:
            raise ValueError(
                "Query cannot be empty."
            )

        self.logger.info(
            "Received query: %s",
            query,
        )

        return query

    # ======================================================
    # Route Query
    # ======================================================

    def identify_query_type(
        self,
        query: str,
    ) -> QueryType:

        query = query.lower()

        for keyword in memory_keywords:
            if keyword in query:
                return QueryType.MEMORY

        for keyword in chat_keywords:
            if keyword in query:
                return QueryType.CHAT

        query_type = QueryType.DOCUMENT

        self.logger.info(
            "Query type: %s",
            query_type,
        )

        return query_type

    # ======================================================
    # Rewrite Query
    # ======================================================

    def prepare_query(
        self,
        query: str,
        query_type: QueryType,
    ) -> str:

        if query_type != QueryType.DOCUMENT:
            return query

        rewritten_query = rewrite_query(
            question=query,
            conversation_history=self.memory.get_history(),
        )

        self.logger.info(
            "Rewritten query: %s",
            rewritten_query,
        )

        return rewritten_query

    # ======================================================
    # Retrieve Documents
    # ======================================================

    def retrieve_documents(
        self,
        query: str,
        query_type: QueryType,
    ) -> list:

        if query_type != QueryType.DOCUMENT:

            self.logger.info(
                "Skipping document retrieval."
            )

            return []

        retrieved_chunks = hybrid_retriever(query=query,
                                            top_k=TOP_K)

        self.logger.info(
            "Retrieved %s chunks.",
            len(retrieved_chunks),
        )

        return retrieved_chunks

    # ======================================================
    # Generate Response
    # ======================================================

    def generate_response(
        self,
        query: str,
        retrieved_chunks: list,
        query_type: QueryType,
    ) -> dict:

        result = generate_answer(
            question=query,
            retrieved_chunks=retrieved_chunks,
            conversation_history=self.memory.get_history(),
            query_type=query_type,
        )

        return result

    # ======================================================
    # Update Memory
    # ======================================================

    def update_memory(
        self,
        original_query: str,
        result: dict,
    ) -> None:

        answer = result.get(
            "answer",
            "",
        )

        self.memory.add_user_message(
            original_query
        )

        self.memory.add_ai_message(
            answer
        )

        self.logger.info(
            "Memory updated successfully."
        )


if __name__ == "__main__":
    pipeline = DocumentRetrievalPipeline()
    question = " "
    result = pipeline.run_pipeline(question)
