#
#  Copyright 2025 The InfiniFlow Authors. All Rights Reserved.
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.
#

import asyncio
import functools
import hashlib
import os
import subprocess
import sys
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import arrow
from loguru import logger


def get_uuid() -> str:
    return uuid.uuid1().hex


# async def download_img(url):
#     if not url:
#         return ""
#     from common.http_client import async_request
#     response = await async_request("GET", url)
#     return "data:" + \
#         response.headers.get('Content-Type', 'image/jpg') + ";" + \
#         "base64," + base64.b64encode(response.content).decode("utf-8")


def hash_str2int(line: str, mod: int = 10**8) -> int:
    return int(hashlib.sha1(line.encode("utf-8")).hexdigest(), 16) % mod


def convert_bytes(size_in_bytes: int) -> str:
    """
    Format size in bytes.
    """
    if size_in_bytes == 0:
        return "0 B"

    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    i = 0
    size = float(size_in_bytes)

    while size >= 1024 and i < len(units) - 1:
        size /= 1024
        i += 1

    if i == 0 or size >= 100:
        return f"{size:.0f} {units[i]}"
    elif size >= 10:
        return f"{size:.1f} {units[i]}"
    else:
        return f"{size:.2f} {units[i]}"


def once(func: callable) -> callable:
    """
    A thread-safe decorator that ensures the decorated function runs exactly once,
    caching and returning its result for all subsequent calls. This prevents
    race conditions in multi-thread environments by using a lock to protect
    the execution state.

    Args:
        func (callable): The function to be executed only once.

    Returns:
        callable: A wrapper function that executes `func` on the first call
                  and returns the cached result thereafter.

    Example:
        @once
        def compute_expensive_value():
            print("Computing...")
            return 42

        # First call: executes and prints
        # Subsequent calls: return 42 without executing
    """
    executed = False
    result = None
    lock = threading.Lock()

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        nonlocal executed, result
        with lock:
            if not executed:
                executed = True
                result = func(*args, **kwargs)
        return result

    return wrapper


@once
def pip_install_torch() -> None:
    device = os.getenv("DEVICE", "cpu")
    if device == "cpu":
        return
    logger.info("[Utils] Installing pytorch")
    pkg_names = ["torch>=2.5.0,<3.0.0"]
    subprocess.check_call([sys.executable, "-m", "pip", "install", *pkg_names])


@once
def _thread_pool_executor() -> ThreadPoolExecutor:
    max_workers_env = os.getenv("THREAD_POOL_MAX_WORKERS", "128")
    try:
        max_workers = int(max_workers_env)
    except ValueError:
        max_workers = 128
    if max_workers < 1:
        max_workers = 1
    return ThreadPoolExecutor(max_workers=max_workers)


async def thread_pool_exec(func: callable, *args: Any, **kwargs: Any) -> Any:
    loop = asyncio.get_running_loop()
    if kwargs:
        func = functools.partial(func, *args, **kwargs)
        return await loop.run_in_executor(_thread_pool_executor(), func)
    return await loop.run_in_executor(_thread_pool_executor(), func, *args)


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
        if not date_str:
            return None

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
        if not unix_timestamp:
            return None

        date_obj = arrow.get(unix_timestamp).replace(tzinfo="Asia/Bangkok")  # GMT+7 timezone
        return date_obj.format(format_str)
    except (ValueError, TypeError):
        # If conversion fails, return the current date string and print a warning
        logger.info(f"Invalid unix timestamp: {unix_timestamp}")
        return arrow.now().replace(tzinfo="Asia/Bangkok").format(format_str)


def convert_db_arr_to_list(db_arr: str) -> list[int]:
    db_arr = db_arr[1:-1].split("][") if db_arr else []
    return db_arr
