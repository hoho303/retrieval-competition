import os

from dotenv import load_dotenv
from config.database import DatabaseConnector, DatabaseConfig

load_dotenv()

DB = DatabaseConnector(
    DatabaseConfig(
        url=os.getenv("DATABASE_URL"),
        pool_size=int(os.getenv("DATABASE_POOL_SIZE", 20)),
        max_overflow=int(os.getenv("DATABASE_MAX_OVERFLOW", 10)),
        echo=bool(os.getenv("DATABASE_ECHO", False)),
    )
)

ACRONYMS_PATH = f"{os.getenv('RESOURCES_DIR')}/acronyms.txt"
TEENCODE_PATH = f"{os.getenv('RESOURCES_DIR')}/teencode.txt"
STOPWORD_QUESTION_PATH = f"{os.getenv('RESOURCES_DIR')}/stopword.txt"

RESOURCES = {}