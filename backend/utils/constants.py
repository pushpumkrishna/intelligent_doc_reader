memory_keywords = [
            "previous",
            "earlier",
            "before",
            "last question",
            "history",
            "conversation",
            "remember"
        ]

chat_keywords = [
            "hello",
            "hi",
            "hey",
            "good morning",
            "good evening"
        ]

# ==========================================================
# Follow-up Indicators
# ==========================================================

FOLLOW_UP_WORDS = {
    "it", "its",
    "they", "them", "their",
    "this", "that", "these", "those",
    "he", "his",
    "she", "her",
    "former", "latter",
    "previous",
}


# ==========================================================
# LLM Configuration
# ==========================================================

MODEL_NAME = "llama3.2"

TEMPERATURE = 0.0

# ==========================================================
# Retrieval Configuration
# ==========================================================

FAISS_DISTANCE_THRESHOLD = 1.5
TOP_K = 5
RRF_K = 60

# ==========================================
# Evaluation Configuration
# ==========================================

EVALUATION_RESULTS_CSV = "evaluation_results.csv"
EVALUATION_RESULTS_EXCEL = "evaluation_results.xlsx"

MAX_RERANK_CANDIDATES = 50

OLLAMA_HOST = "http://host.docker.internal:11434"
