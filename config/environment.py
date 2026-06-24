import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import TypeAdapter

TYPE_ADAPTER = TypeAdapter(bool)

class AppEnvConfig:
    def __init__(self):
        # Load environment variables from the .env file in the specified base directory
        load_dotenv(Path(__file__).resolve().parent.parent / ".env", override=True)
        # Base environment
        self.environment = os.getenv("ENVIRONMENT", "local")
        self.debug = TYPE_ADAPTER.validate_python(os.getenv("DEBUG", default=False))

        # Postgres
        self.postgres_url = os.getenv("DATABASE_URL")
        self.postgres_ai_url = os.getenv("DATABASE_URL")
        self.postgres_old_ai_url = os.getenv("POSTGRES_OLD_AI_URL")
        self.postgres_old_htpl_url = os.getenv("POSTGRES_OLD_HTPL_URL")

        # LLM
        self.litellm_key = os.getenv("LITELLM_API_KEY")
        self.litellm_base_url = os.getenv("LITELLM_BASE_URL")
        self.llm_model_name = os.getenv("LLM_MODEL_NAME")

        # Qdrant
        self.qdrant_host_url = os.getenv("QDRANT_HOST_URL")
        self.qdrant_host = os.getenv("QDRANT_HOST")
        self.qdrant_port = os.getenv("QDRANT_PORT")
        self.qdrant_grpc_port = os.getenv("QDRANT_GRPC_PORT")
        self.qdrant_api_key = os.getenv("QDRANT_API_KEY")

        # Validate that required environment variables are present
        self._validate()

    def _validate(self) -> None:
        # The List of required environment variables
        # Check if any of the required variables are empty
        # Raise an error if any required variable is missing
        field_required = [
            "postgres_ai_url",
            "postgres_old_ai_url",
            "postgres_old_htpl_url",
            "litellm_key",
            "litellm_base_url",
            "qdrant_host_url",
            "qdrant_host",
            "qdrant_port",
            "qdrant_grpc_port",
            "qdrant_api_key",
            "llm_model_name",
        ]
        for field in field_required:
            if not getattr(self, field):
                raise ValueError(f"{field} is required")


@lru_cache(maxsize=1)
def get_env() -> AppEnvConfig:
    # Create and return a singleton instance of _Env
    # Uses lru_cache to memoize the result, ensuring only one instance is created
    # Uses the parent directory of the current file as the base directory
    return AppEnvConfig()


# Create a global environment configuration instance
ENV = get_env()
