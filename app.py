import logging
from enum import Enum
from backend.llm.query_rewriter import rewrite_query
from backend.memory.memory import ConversationMemory
from backend.preprocessing.vector_store import build_vector_store
from backend.retrievers.hybrid_retriever import hybrid_retriever
from backend.utils.constants import *
from backend.llm.generator import generate_answer, stream_answer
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


# ==========================================================
# Streaming Response Pipeline
# ==========================================================

class StreamingRetrievalPipeline:

    def __init__(self):

        setup_logger()
        build_vector_store()

        self.logger = logging.getLogger(__name__)

        self.memory = ConversationMemory(
            max_history=5
        )

    # ======================================================
    # Main Streaming Pipeline
    # ======================================================

    def run_stream_pipeline(self, query: str):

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

        full_answer = ""

        for token in self.generate_stream_response(
                query=rewritten_query,
                retrieved_chunks=retrieved_chunks,
                query_type=query_type,
        ):
            full_answer += token

            yield token

        self.update_memory(
            original_query=query,
            answer=full_answer,
        )

    # ======================================================
    # Validate Query
    # ======================================================

    def validate_query(self, query: str):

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
            "Received streaming query: %s",
            query
        )

        return query

    # ======================================================
    # Route Query
    # ======================================================

    def identify_query_type(self, query):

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
    # Prepare Query
    # ======================================================

    def prepare_query(
            self,
            query,
            query_type
    ):

        if query_type == QueryType.DOCUMENT:

            rewritten_query = rewrite_query(
                question=query,
                conversation_history=self.memory.get_history(),
            )

            self.logger.info(
                "Rewritten Query: %s",
                rewritten_query
            )

            return rewritten_query


        elif query_type == QueryType.MEMORY:

            self.logger.info(
                "Memory query detected. Skipping retrieval."
            )


        elif query_type == QueryType.CHAT:

            self.logger.info(
                "Chat query detected. Skipping retrieval."
            )

        return query

    # ======================================================
    # Retrieve Documents
    # ======================================================

    def retrieve_documents(
            self,
            query,
            query_type
    ):

        if query_type != QueryType.DOCUMENT:
            return []

        retrieved_chunks = hybrid_retriever(
            query=query,
            top_k=TOP_K,
        )

        self.logger.info(
            "Retrieved %s chunks",
            len(retrieved_chunks)
        )

        return retrieved_chunks

    # ======================================================
    # Stream LLM Response
    # ======================================================

    def generate_stream_response(
            self,
            query,
            retrieved_chunks,
            query_type
    ):

        for token in stream_answer(
                question=query,
                retrieved_chunks=retrieved_chunks,
                conversation_history=self.memory.get_history(),
                query_type=query_type,
        ):
            yield token

    # ======================================================
    # Update Memory
    # ======================================================

    def update_memory(
            self,
            original_query,
            answer
    ):

        self.memory.add_user_message(
            original_query
        )

        self.memory.add_ai_message(
            answer
        )

        self.logger.info(
            "Streaming completed."
        )


if __name__ == "__main__":
    pipeline = DocumentRetrievalPipeline()
    question = " "
    result = pipeline.run_pipeline(question)
