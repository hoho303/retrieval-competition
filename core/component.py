import asyncio
import os
from collections.abc import Callable
from typing import Any

from loguru import logger

from core.decorator import timeout
from core.utils import thread_pool_exec


class ComponentParam:
    pass


class Component:
    def __init__(self, name: str, param: ComponentParam):
        self.name = name
        self.inputs = {}
        self.outputs = {}
        self._param = param
        self._callback: Callable[..., Any] | None = None

    def set_callback(self, callback: Callable[..., Any] | None) -> None:
        self._callback = callback

    async def emit_progress(self, progress: float, message: str, **metadata: Any) -> None:
        if self._callback:
            if asyncio.iscoroutinefunction(self._callback):
                await self._callback(self.name, progress, message, **metadata)
            else:
                self._callback(self.name, progress, message, **metadata)

    def __str__(self) -> str:
        return f"""
        Component: {self.name}
        Params: {self._param}
        """

    def invoke(self, **kwargs: Any) -> None:
        try:
            self._invoke(**kwargs)
        except Exception as e:
            logger.error(f"[Component] Error invoking component {self.name}: {e}")
            raise e

        return self.get_output()

    async def invoke_async(self, **kwargs: Any) -> None:
        try:
            fn_async = getattr(self, "_invoke_async", None)
            if fn_async and asyncio.iscoroutinefunction(fn_async):
                await fn_async(**kwargs)
            elif asyncio.iscoroutinefunction(self._invoke):
                await self._invoke(**kwargs)
            else:
                await thread_pool_exec(self._invoke, **kwargs)
        except Exception as e:
            logger.error(f"[Component] Error invoking component {self.name}: {e}")
            raise e

        return self.get_output()

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    def _invoke(self, **kwargs: Any) -> Any:
        raise NotImplementedError("Subclasses must implement this method")

    def get_component_name(self) -> str:
        return self.name

    def get_param(self) -> ComponentParam:
        return self._param

    def set_output(self, key: str, value: Any) -> None:
        self.outputs[key] = value

    def get_output(self, key: str | None = None) -> Any:
        if key:
            return self.outputs[key]
        return self.outputs
