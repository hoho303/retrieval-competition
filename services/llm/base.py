import asyncio
import os
from typing import Any

from core.component import Component, ComponentParam
from core.decorator import timeout
from services.llm.chat_model import ChatModelFactory, LLMResult
from services.prompt import PromptManager


class LLMToolParam(ComponentParam):
    def __init__(self, model_config: dict, tool_prompt_config: dict):
        self.model_config = model_config
        self.tool_prompt_config = tool_prompt_config
        super().__init__()


class LLMTool(Component):
    def __init__(self, name: str, param: LLMToolParam):
        super().__init__(name, param)
        self.model = ChatModelFactory.create(
            model_name=self._param.model_config["model_name"], 
            provider=self._param.model_config["provider"],
            default_temperature=0.0)
        self.prompt_manager = PromptManager.get_instance()
        self.system_prompt = self.prompt_manager.get_prompt(self._param.tool_prompt_config["system_prompt"])

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    async def _invoke(self, **kwargs: Any) -> LLMResult:
        response = await self.model.chat(
            messages=[
                {"role": "system", "content": self.system_prompt.template},
                {
                    "role": "user",
                    "content": self.prompt_manager.render(self._param.tool_prompt_config["user_prompt"], **kwargs),
                },
            ]
        )

        return response

    async def invoke_async(self, **kwargs: Any) -> LLMResult:
        return await self._invoke(**kwargs)

    async def batch_async(self, batch_kwargs: list[dict[str, Any]]) -> list[LLMResult | BaseException]:
        return await asyncio.gather(*(self.invoke_async(**kwargs) for kwargs in batch_kwargs), return_exceptions=True)
