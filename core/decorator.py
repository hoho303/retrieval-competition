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
import os
import queue
import threading
from collections.abc import Callable, Coroutine
from functools import wraps
from typing import Any


def singleton(cls: Any) -> Callable:
    """Decorator để biến một class thành Singleton."""
    instances = {}

    def get_instance(*args: Any, **kwargs: Any) -> Any:
        # Nếu class chưa từng được khởi tạo, ta tạo mới và lưu vào dict
        if cls not in instances:
            instances[cls] = cls(*args, **kwargs)

        # Trả về instance duy nhất đã lưu
        return instances[cls]

    return get_instance


TimeoutException = type[BaseException] | BaseException
OnTimeoutCallback = Callable[..., Any] | Coroutine[Any, Any, Any]


def timeout(
    seconds: float | int | str | None = None,
    attempts: int = 2,
    *,
    exception: TimeoutException | None = None,
    on_timeout: OnTimeoutCallback | None = None,
) -> Callable:
    if isinstance(seconds, str):
        seconds = float(seconds)

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            result_queue = queue.Queue(maxsize=1)

            def target() -> None:
                try:
                    result = func(*args, **kwargs)
                    result_queue.put(result)
                except Exception as e:
                    result_queue.put(e)

            thread = threading.Thread(target=target)
            thread.daemon = True
            thread.start()

            for _a in range(attempts):
                try:
                    if os.environ.get("ENABLE_TIMEOUT_ASSERTION"):
                        result = result_queue.get(timeout=seconds)
                    else:
                        result = result_queue.get()
                    if isinstance(result, Exception):
                        raise result
                    return result
                except queue.Empty:
                    pass
            raise TimeoutError(f"Function '{func.__name__}' timed out after {seconds} seconds and {attempts} attempts.")

        @wraps(func)
        async def async_wrapper(*args, **kwargs) -> Any:
            if seconds is None:
                return await func(*args, **kwargs)

            for a in range(attempts):
                try:
                    if os.environ.get("ENABLE_TIMEOUT_ASSERTION"):
                        return await asyncio.wait_for(func(*args, **kwargs), timeout=seconds)
                    else:
                        return await func(*args, **kwargs)
                except TimeoutError:
                    if a < attempts - 1:
                        continue
                    if on_timeout is not None:
                        if callable(on_timeout):
                            result = on_timeout()
                            if isinstance(result, Coroutine):
                                return await result
                            return result
                        return on_timeout

                    if exception is None:
                        raise TimeoutError(
                            f"Operation timed out after {seconds} seconds and {attempts} attempts."
                        ) from None

                    if isinstance(exception, BaseException):
                        raise exception from None

                    if isinstance(exception, type) and issubclass(exception, BaseException):
                        raise exception(
                            f"Operation timed out after {seconds} seconds and {attempts} attempts."
                        ) from None

                    raise RuntimeError("Invalid exception type provided") from None

        if asyncio.iscoroutinefunction(func):
            return async_wrapper
        return wrapper

    return decorator
