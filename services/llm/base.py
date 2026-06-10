import asyncio
import json
import os
import sys
import threading
import time
import traceback
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any
from uuid import uuid4

from loguru import logger
from pydantic import BaseModel

from core.component import Component, ComponentParam
from core.decorator import timeout
from services.llm.chat_model import ChatModelFactory, LLMResult
from services.prompt import PromptManager


class LLMToolParam(ComponentParam):
    def __init__(
        self,
        model_config: dict,
        tool_prompt_config: dict,
        response_schema: type[BaseModel] | None = None,
        retry_count: int = 2,
        retry_delay: float = 1.0,
    ):
        self.model_config = model_config
        self.tool_prompt_config = tool_prompt_config
        self.response_schema = response_schema
        self.retry_count = max(0, int(retry_count))
        self.retry_delay = max(0.0, float(retry_delay))
        super().__init__()


class LLMTool(Component):
    _TRACE_SENSITIVE_KEYS = (
        "api_key",
        "apikey",
        "authorization",
        "password",
        "secret",
        "access_token",
        "refresh_token",
    )
    _trace_file: Path | None = None
    _trace_started_at: datetime | None = None
    _trace_records: list[dict[str, Any]] = []
    _trace_lock = threading.Lock()

    def __init__(self, name: str, param: LLMToolParam):
        super().__init__(name, param)
        self.model = ChatModelFactory.create(
            **self._param.model_config)
        self.prompt_manager = PromptManager.get_instance()
        self.system_prompt = self.prompt_manager.get_prompt(
            self._param.tool_prompt_config["system_prompt"]
        )
        self.last_trace_file: Path | None = None

    @timeout(int(os.environ.get("COMPONENT_EXEC_TIMEOUT", 10 * 60)))
    async def _invoke(self, **kwargs: Any) -> LLMResult:
        started_at = datetime.now().astimezone()
        start_time = time.perf_counter()
        messages: list[dict[str, str]] = []
        call_params = {
            "seed": 42,
        }
        if self._param.response_schema is not None:
            call_params["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": self._param.response_schema.__name__,
                    "strict": True,
                    "schema": self._param.response_schema.model_json_schema(),
                },
            }
        response: LLMResult | None = None
        error: dict[str, str] | None = None

        try:
            messages = [
                {"role": "system", "content": self.system_prompt.template},
                {
                    "role": "user",
                    "content": self.prompt_manager.render(
                        self._param.tool_prompt_config["user_prompt"],
                        **kwargs,
                    ),
                },
            ]
            total_attempts = self._param.retry_count + 1
            for attempt in range(1, total_attempts + 1):
                try:
                    response = await self.model.chat(
                        messages=messages,
                        **call_params
                    )
                    break
                except Exception as e:
                    if attempt >= total_attempts:
                        raise
                    logger.warning(
                        f"LLMTool '{self.name}' failed attempt {attempt}/{total_attempts}: {e}. "
                        f"Retrying in {self._param.retry_delay}s..."
                    )
                    await asyncio.sleep(self._param.retry_delay)
        except Exception as e:
            error = {
                "type": e.__class__.__name__,
                "message": str(e),
                "traceback": traceback.format_exc(),
            }
            raise
        finally:
            try:
                self.last_trace_file = self._write_trace_file(
                    started_at=started_at,
                    duration_ms=(time.perf_counter() - start_time) * 1000,
                    messages=messages,
                    call_params=call_params,
                    inputs=kwargs,
                    response=response,
                    error=error,
                )
                # logger.info(f"LLM trace saved: {self.last_trace_file}")
            except Exception as e:
                logger.warning(f"Failed to write LLM trace for tool='{self.name}': {e}")

        return response

    async def invoke_async(self, **kwargs: Any) -> LLMResult:
        return await self._invoke(**kwargs)

    async def batch_async(self, batch_kwargs: list[dict[str, Any]]) -> list[LLMResult | BaseException]:
        return await asyncio.gather(
            *(self.invoke_async(**kwargs) for kwargs in batch_kwargs),
            return_exceptions=True
        )

    def _write_trace_file(
        self,
        *,
        started_at: datetime,
        duration_ms: float,
        messages: list[dict[str, str]],
        call_params: dict[str, Any],
        inputs: dict[str, Any],
        response: LLMResult | None,
        error: dict[str, str] | None,
    ) -> Path:
        response_data = None
        if response is not None:
            response_data = {
                "content": response.content,
                "total_tokens": response.total_tokens,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "finish_reason": response.finish_reason,
                "raw": response.raw,
            }

        record = {
            "tool_name": self.name,
            "started_at": started_at,
            "duration_ms": duration_ms,
            "messages": messages,
            "call_params": call_params,
            "inputs": inputs,
            "model_config": self._param.model_config,
            "prompt_config": self._param.tool_prompt_config,
            "response": response_data,
            "error": error,
        }

        trace_dir = Path(os.environ.get("LLM_TRACE_DIR", "results/llm_traces"))
        with self.__class__._trace_lock:
            if self.__class__._trace_file is None:
                trace_dir.mkdir(parents=True, exist_ok=True)
                trace_started_at = datetime.now().astimezone()
                entrypoint = Path(sys.argv[0]).stem
                if not entrypoint or entrypoint == "-":
                    entrypoint = "python"
                safe_entrypoint = "".join(
                    char if char.isalnum() or char in ("-", "_") else "_"
                    for char in entrypoint
                ).strip("_")
                file_name = (
                    f"{trace_started_at.strftime('%Y%m%d_%H%M%S')}_"
                    f"{safe_entrypoint or 'python'}_llm_trace_"
                    f"{os.getpid()}_{uuid4().hex[:8]}.html"
                )
                self.__class__._trace_file = trace_dir / file_name
                self.__class__._trace_started_at = trace_started_at

            self.__class__._trace_records.append(record)
            trace_file = self.__class__._trace_file
            trace_started_at = self.__class__._trace_started_at or started_at
            trace_records = list(self.__class__._trace_records)

            success_count = sum(1 for item in trace_records if not item["error"])
            error_count = len(trace_records) - success_count
            total_tokens = sum(
                item["response"]["total_tokens"]
                for item in trace_records
                if item["response"] is not None
            )
            entry_blocks = "\n".join(
                self._render_trace_entry(index, item, index == len(trace_records))
                for index, item in enumerate(trace_records, start=1)
            )
            nav_blocks = "\n".join(
                self._render_trace_nav_item(index, item, index == len(trace_records))
                for index, item in enumerate(trace_records, start=1)
            )
            summary_blocks = "\n".join(
                f"""
                <div class="metric">
                    <span>{escape(label)}</span>
                    <strong>{escape(str(value))}</strong>
                </div>
                """
                for label, value in [
                    ("Started At", trace_started_at.isoformat()),
                    ("Entrypoint", Path(sys.argv[0]).name or "python"),
                    ("Calls", len(trace_records)),
                    ("Success", success_count),
                    ("Errors", error_count),
                    ("Total Tokens", total_tokens),
                ]
            )

            html = f"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>LLM Trace Run</title>
    <style>
        :root {{
            --bg: #f6f7f9;
            --panel: #ffffff;
            --text: #111827;
            --muted: #6b7280;
            --border: #d8dee8;
            --error: #b91c1c;
            --success: #047857;
            --code-bg: #f8fafc;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            background: var(--bg);
            color: var(--text);
            font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
            line-height: 1.5;
        }}
        main {{
            width: min(1440px, calc(100vw - 40px));
            margin: 28px auto 48px;
        }}
        .page-header,
        .entry-header {{
            display: flex;
            justify-content: space-between;
            gap: 20px;
            margin-bottom: 18px;
        }}
        h1 {{ margin: 0 0 6px; font-size: 28px; line-height: 1.2; }}
        h2 {{ margin: 0 0 12px; font-size: 18px; }}
        h3 {{ margin: 0 0 4px; font-size: 18px; }}
        .muted {{ color: var(--muted); margin: 0; }}
        .badge {{
            border-radius: 999px;
            background: var(--success);
            color: white;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 7px 11px;
            height: fit-content;
        }}
        .badge.error {{ background: var(--error); }}
        .metrics {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }}
        .trace-layout {{
            display: grid;
            grid-template-columns: 330px minmax(0, 1fr);
            gap: 18px;
            align-items: start;
        }}
        .trace-sidebar {{
            position: sticky;
            top: 18px;
            max-height: calc(100vh - 36px);
            overflow: auto;
            padding: 14px;
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
            box-shadow: 0 1px 2px rgb(15 23 42 / 0.05);
        }}
        .trace-search {{
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 6px;
            color: var(--text);
            font: inherit;
            margin-bottom: 12px;
            padding: 10px 11px;
        }}
        .trace-list {{
            display: grid;
            gap: 8px;
        }}
        .trace-nav-item {{
            width: 100%;
            border: 1px solid var(--border);
            border-radius: 8px;
            background: #ffffff;
            color: var(--text);
            cursor: pointer;
            display: block;
            padding: 10px;
            text-align: left;
        }}
        .trace-nav-item:hover,
        .trace-nav-item.active {{
            border-color: #2563eb;
            background: #eff6ff;
        }}
        .trace-nav-head {{
            display: flex;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 6px;
        }}
        .trace-nav-status {{
            color: var(--success);
            font-size: 11px;
            font-weight: 700;
        }}
        .trace-nav-status.error {{ color: var(--error); }}
        .trace-query {{
            color: var(--text);
            display: block;
            font-size: 13px;
            line-height: 1.35;
            overflow-wrap: anywhere;
        }}
        .trace-meta {{
            color: var(--muted);
            display: block;
            font-size: 12px;
            margin-top: 7px;
        }}
        .metric,
        .panel,
        details {{
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 8px;
            box-shadow: 0 1px 2px rgb(15 23 42 / 0.05);
        }}
        .metric {{ padding: 14px 16px; }}
        .metric span {{
            display: block;
            color: var(--muted);
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 5px;
        }}
        .metric strong {{ display: block; font-size: 15px; overflow-wrap: anywhere; }}
        .panel {{
            padding: 18px;
            margin-bottom: 16px;
        }}
        .entry {{ display: none; }}
        .entry.active {{ display: block; }}
        .message {{
            border: 1px solid var(--border);
            border-radius: 8px;
            overflow: hidden;
            margin-bottom: 12px;
        }}
        .message-role {{
            background: #eef2ff;
            color: #3730a3;
            font-size: 12px;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 8px 12px;
            text-transform: uppercase;
        }}
        pre {{
            margin: 0;
            padding: 14px;
            overflow: auto;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            background: var(--code-bg);
            color: #0f172a;
            font: 13px/1.55 "SFMono-Regular", Consolas, "Liberation Mono", monospace;
        }}
        .response pre {{ background: #f0fdf4; }}
        details {{ margin-bottom: 12px; overflow: hidden; }}
        summary {{
            cursor: pointer;
            padding: 12px 14px;
            font-weight: 700;
        }}
        details pre {{ border-top: 1px solid var(--border); }}
        @media (max-width: 640px) {{
            main {{ width: min(100vw - 24px, 1180px); margin-top: 18px; }}
            .trace-layout {{ display: block; }}
            .trace-sidebar {{
                position: static;
                max-height: 280px;
                margin-bottom: 16px;
            }}
            .page-header,
            .entry-header {{ display: block; }}
            .badge {{ display: inline-block; margin-top: 12px; }}
        }}
    </style>
</head>
<body>
    <main>
        <header class="page-header">
            <div>
                <h1>LLM Trace Run</h1>
                <p class="muted">One HTML file for this Python process.</p>
            </div>
            <div class="badge {'error' if error_count else ''}">{'ERROR' if error_count else 'SUCCESS'}</div>
        </header>

        <section class="metrics">
            {summary_blocks}
        </section>

        <div class="trace-layout">
            <aside class="trace-sidebar">
                <input class="trace-search" id="trace-search" type="search" placeholder="Filter query or tool">
                <div class="trace-list" id="trace-list">
                    {nav_blocks}
                </div>
            </aside>
            <section class="trace-content">
                {entry_blocks}
            </section>
        </div>
    </main>
    <script>
        (() => {{
            const items = Array.from(document.querySelectorAll("[data-trace-target]"));
            const entries = Array.from(document.querySelectorAll("[data-trace-entry]"));
            const search = document.getElementById("trace-search");

            function selectEntry(id) {{
                items.forEach((item) => item.classList.toggle("active", item.dataset.traceTarget === id));
                entries.forEach((entry) => entry.classList.toggle("active", entry.id === id));
                if (window.location.hash !== "#" + id) {{
                    history.replaceState(null, "", "#" + id);
                }}
            }}

            items.forEach((item) => {{
                item.addEventListener("click", () => selectEntry(item.dataset.traceTarget));
            }});

            search.addEventListener("input", () => {{
                const value = search.value.trim().toLowerCase();
                items.forEach((item) => {{
                    item.hidden = Boolean(value) && !item.dataset.search.includes(value);
                }});
                const activeItem = items.find((item) => item.classList.contains("active") && !item.hidden);
                const firstVisible = items.find((item) => !item.hidden);
                if (!activeItem && firstVisible) {{
                    selectEntry(firstVisible.dataset.traceTarget);
                }}
            }});

            const target = window.location.hash.slice(1);
            if (target && document.getElementById(target)) {{
                selectEntry(target);
            }}
        }})();
    </script>
</body>
</html>
"""
            trace_file.write_text(html, encoding="utf-8")
            return trace_file

    def _render_trace_nav_item(self, index: int, record: dict[str, Any], active: bool) -> str:
        error = record["error"]
        response_data = record["response"]
        status = "ERROR" if error else "SUCCESS"
        token_count = response_data["total_tokens"] if response_data else 0
        preview = self._get_trace_preview(record)
        search_text = f"{record['tool_name']} {preview}".lower()
        active_class = " active" if active else ""
        error_class = " error" if error else ""

        return f"""
        <button
            type="button"
            class="trace-nav-item{active_class}"
            data-trace-target="trace-entry-{index}"
            data-search="{escape(search_text)}"
        >
            <span class="trace-nav-head">
                <strong>#{index} {escape(record['tool_name'])}</strong>
                <span class="trace-nav-status{error_class}">{status}</span>
            </span>
            <span class="trace-query">{escape(preview)}</span>
            <span class="trace-meta">{record['duration_ms']:.0f} ms | {token_count} tokens</span>
        </button>
        """

    def _render_trace_entry(self, index: int, record: dict[str, Any], active: bool) -> str:
        error = record["error"]
        response_data = record["response"]
        status = "ERROR" if error else "SUCCESS"
        active_class = " active" if active else ""
        token_count = response_data["total_tokens"] if response_data else 0
        prompt_tokens = response_data["prompt_tokens"] if response_data else 0
        completion_tokens = response_data["completion_tokens"] if response_data else 0
        finish_reason = response_data["finish_reason"] if response_data else "-"
        response_content = response_data["content"] if response_data else ""

        message_blocks = "\n".join(
            f"""
            <section class="message">
                <div class="message-role">{escape(message.get("role", "unknown"))}</div>
                <pre>{escape(message.get("content", ""))}</pre>
            </section>
            """
            for message in record["messages"]
        ) or '<p class="muted">No messages rendered.</p>'

        detail_blocks = "\n".join(
            f"""
        <details>
            <summary>{escape(title)}</summary>
            <pre>{self._render_trace_value(value)}</pre>
        </details>
        """
            for title, value in [
                ("Call Params", record["call_params"]),
                ("Inputs", record["inputs"]),
                ("Model Config", record["model_config"]),
                ("Prompt Config", record["prompt_config"]),
                ("Response", record["response"]),
                ("Error", record["error"]),
            ]
            if value is not None
        )
        metric_blocks = "\n".join(
            f"""
            <div class="metric">
                <span>{escape(label)}</span>
                <strong>{escape(str(value))}</strong>
            </div>
            """
            for label, value in [
                ("Tool", record["tool_name"]),
                ("Model", record["model_config"].get("model_name", "-")),
                ("Provider", record["model_config"].get("provider", "-")),
                ("Duration", f"{record['duration_ms']:.0f} ms"),
                ("Total Tokens", token_count),
                ("Prompt Tokens", prompt_tokens),
                ("Completion Tokens", completion_tokens),
                ("Finish Reason", finish_reason),
            ]
        )

        return f"""
        <section class="entry{active_class}" id="trace-entry-{index}" data-trace-entry>
        <header class="entry-header">
            <div>
                <h3>#{index} {escape(record['tool_name'])}</h3>
                <p class="muted">{escape(record['started_at'].isoformat())}</p>
            </div>
            <div class="badge {'error' if error else ''}">{status}</div>
        </header>

        <section class="metrics">
            {metric_blocks}
        </section>

        <section class="panel">
            <h2>Messages</h2>
            {message_blocks}
        </section>

        <section class="panel response">
            <h2>Assistant Response</h2>
            <pre>{escape(response_content)}</pre>
        </section>

        {detail_blocks}
        </section>
        """

    def _get_trace_preview(self, record: dict[str, Any]) -> str:
        inputs = record["inputs"]
        for key in ("user_input", "query", "question", "input"):
            if inputs.get(key):
                return self._truncate_trace_text(inputs[key])

        for message in reversed(record["messages"]):
            if message.get("role") == "user" and message.get("content"):
                return self._truncate_trace_text(message["content"])

        return record["tool_name"]

    def _truncate_trace_text(self, value: Any, limit: int = 150) -> str:
        text = " ".join(str(value).split())
        if len(text) <= limit:
            return text
        return text[:limit - 3].rstrip() + "..."

    def _render_trace_value(self, value: Any) -> str:
        return escape(json.dumps(
            self._redact_trace_value(value),
            ensure_ascii=False,
            indent=2,
            default=str,
        ))

    def _redact_trace_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            redacted_value = {}
            for key, item in value.items():
                trace_key = str(key).lower().replace("-", "_")
                if any(sensitive_key in trace_key for sensitive_key in self._TRACE_SENSITIVE_KEYS):
                    redacted_value[key] = "***REDACTED***"
                else:
                    redacted_value[key] = self._redact_trace_value(item)
            return redacted_value
        if isinstance(value, list):
            return [self._redact_trace_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(self._redact_trace_value(item) for item in value)
        return value
