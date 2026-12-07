import os

from dotenv import load_dotenv

load_dotenv()  # reads .env; real environment variables take priority


class Settings:
    DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./algoridge.db")

    # "dev": user_id comes from the request body. "google": verified Google ID token.
    AUTH_MODE = os.getenv("AUTH_MODE", "dev")
    GOOGLE_CLIENT_ID = os.getenv("GOOGLE_CLIENT_ID", "")

    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    GROQ_TIMEOUT_SECONDS = float(os.getenv("GROQ_TIMEOUT_SECONDS", "5"))
    ENABLE_LLM_EXPLANATION = os.getenv("ENABLE_LLM_EXPLANATION", "true").lower() == "true"

    CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",")]
    EMBEDDING_MODEL = os.getenv(
        "EMBEDDING_MODEL",
        "sentence-transformers/all-MiniLM-L6-v2",
    )
    EMBEDDING_DEVICE = os.getenv("EMBEDDING_DEVICE", "cpu")
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "32"))
    QDRANT_PATH = os.getenv("QDRANT_PATH", "./data/qdrant")
    QDRANT_COLLECTION = os.getenv(
        "QDRANT_COLLECTION",
        "financial_knowledge",
    )


settings = Settings()