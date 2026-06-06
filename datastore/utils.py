import arrow
from loguru import logger


def to_unix_timestamp(date_str: str) -> int:
    """
    Convert a date string to a unix timestamp (seconds since epoch) in GMT+7 (Hanoi, Vietnam).

    Args:
        date_str: The date string to convert.

    Returns:
        The unix timestamp corresponding to the date string in GMT+7.

    If the date string cannot be parsed as a valid date format, returns the current unix timestamp and prints a warning.
    """
    try:
        date_obj = arrow.get(date_str).replace(tzinfo="Asia/Bangkok")  # GMT+7 timezone
        return int(date_obj.timestamp())
    except arrow.parser.ParserError:
        # If parsing fails, return the current unix timestamp and print a warning
        logger.info(f"Invalid date format: {date_str}")
        return int(arrow.now().replace(tzinfo="Asia/Bangkok").timestamp())


def from_unix_timestamp(unix_timestamp: int, format_str: str = "DD-MM-YYYY HH:mm:ss") -> str:
    """
    Convert a unix timestamp to a date string in GMT+7 (Hanoi, Vietnam).

    Args:
        unix_timestamp: The unix timestamp to convert (seconds since epoch).
        format_str: The format string for the output date string. Default is 'DD-MM-YYYY HH:mm:ss'.

    Returns:
        The date string corresponding to the unix timestamp in GMT+7.

    If the unix timestamp is invalid, returns the current date string and prints a warning.
    """
    try:
        date_obj = arrow.get(unix_timestamp).replace(tzinfo="Asia/Bangkok")  # GMT+7 timezone
        return date_obj.format(format_str)
    except (ValueError, TypeError):
        # If conversion fails, return the current date string and print a warning
        logger.info(f"Invalid unix timestamp: {unix_timestamp}")
        return arrow.now().replace(tzinfo="Asia/Bangkok").format(format_str)
