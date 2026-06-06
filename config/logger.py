import logging

from app.config.environment import ENV

if not ENV.debug:
    # Disable httpx INFO logging (only show warnings or errors)
    logging.getLogger("httpx").setLevel(logging.WARNING)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)
