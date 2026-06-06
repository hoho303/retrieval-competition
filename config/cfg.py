import os

from dotenv import load_dotenv

load_dotenv()

ACRONYMS_PATH = f"{os.getenv('RESOURCES_DIR')}/acronyms.txt"
TEENCODE_PATH = f"{os.getenv('RESOURCES_DIR')}/teencode.txt"
STOPWORD_QUESTION_PATH = f"{os.getenv('RESOURCES_DIR')}/stopword.txt"