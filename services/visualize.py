import json
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any


class LegalVisualizer:
    def save_predictions(self, data: list[dict], results: list[Any], output_dir: str) -> Path:
        base_dir = Path(output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        result_map = self._make_result_map(results)
        total_docs = 0
        blocks = []

        for item in data:
            query_id = str(item["id"])
            result = result_map.get(query_id, {})
            retrieved_doc_ids = result.get("retrieved_doc_ids", [])
            scores = result.get("scores", [])
            docs = self._get_detail_docs(result)
            total_docs += len(retrieved_doc_ids)

            status = "has_docs" if retrieved_doc_ids else "no_docs"
            top_score = scores[0] if scores else None
            blocks.append(f"""
                <section class="query-card" data-query-card data-status="{status}">
                    <div class="query-head">
                        <div>
                            <div class="query-id">{self._html(query_id)}</div>
                            <h2>{self._html(item["input"])}</h2>
                        </div>
                        <div class="query-stats">
                            <span>{len(retrieved_doc_ids)} docs</span>
                            <span>top score {self._score(top_score)}</span>
                        </div>
                    </div>
                    {self._render_doc_table(retrieved_doc_ids, scores, docs)}
                </section>
            """)

        avg_docs = total_docs / len(data) if data else 0
        summary = f"""
            <div class="summary-grid">
                <div class="summary-item"><strong>{len(data)}</strong><span>queries</span></div>
                <div class="summary-item"><strong>{len(result_map)}</strong><span>predictions</span></div>
                <div class="summary-item"><strong>{total_docs}</strong><span>retrieved docs</span></div>
                <div class="summary-item"><strong>{avg_docs:.2f}</strong><span>avg docs/query</span></div>
            </div>
        """

        file_path = base_dir / "predictions.html"
        file_path.write_text(
            self._page(
                title="Inference Visualization",
                summary=summary,
                body="\n".join(blocks),
                status_options=[
                    ("all", "All"),
                    ("has_docs", "Has docs"),
                    ("no_docs", "No docs"),
                ],
            ),
            encoding="utf-8"
        )
        return file_path

    def save_eval(
        self,
        data: list[dict],
        results: list[Any],
        eval_results: dict,
        output_dir: str
        ) -> Path:

        base_dir = Path(output_dir)
        base_dir.mkdir(parents=True, exist_ok=True)

        result_map = self._make_result_map(results)
        detail_map = {
            str(item["query_id"]): item
            for item in eval_results.get("details", [])
        }
        full_match = 0
        partial_match = 0
        missing = set(eval_results.get("missing_predictions", []))
        blocks = []

        for item in data:
            query_id = str(item["id"])
            result = result_map.get(query_id, {})
            detail = detail_map.get(query_id, {})
            label = detail.get("label", item.get("label", []))
            retrieved_doc_ids = detail.get("retrieved_doc_ids", result.get("retrieved_doc_ids", []))
            scores = result.get("scores", [])
            docs = self._get_detail_docs(result)

            hit_count = detail.get("hit_count", 0)
            is_full_match = detail.get("is_full_match", False)
            if query_id in missing:
                status = "missing"
            elif is_full_match:
                status = "full_match"
                full_match += 1
            elif hit_count > 0:
                status = "partial_match"
                partial_match += 1
            else:
                status = "miss"

            blocks.append(f"""
                <section class="query-card" data-query-card data-status="{status}">
                    <div class="query-head">
                        <div>
                            <div class="query-id">{self._html(query_id)}</div>
                            <h2>{self._html(item["input"])}</h2>
                        </div>
                        <div class="query-stats {status}">
                            <span>{status.replace("_", " ")}</span>
                            <span>{hit_count}/{len(label)} hits</span>
                        </div>
                    </div>
                    <div class="score-grid">
                        {self._metric("precision", detail.get("precision", 0.0))}
                        {self._metric("recall", detail.get("recall", 0.0))}
                        {self._extra_metrics(detail)}
                    </div>
                    <div class="label-block">
                        <div class="block-title">Expected references</div>
                        {self._chips(label, set(retrieved_doc_ids))}
                    </div>
                    {self._render_doc_table(retrieved_doc_ids, scores, docs, set(label))}
                </section>
            """)

        metric_html = "\n".join(
            self._metric(metric, score)
            for metric, score in eval_results.get("metrics", {}).items()
        )
        miss_count = len(data) - full_match - partial_match - len(missing)
        summary = f"""
            <div class="summary-grid">
                <div class="summary-item"><strong>{eval_results.get("num_queries", len(data))}</strong><span>queries</span></div>
                <div class="summary-item"><strong>{eval_results.get("top_k", "")}</strong><span>top k</span></div>
                <div class="summary-item good"><strong>{full_match}</strong><span>full match</span></div>
                <div class="summary-item warn"><strong>{partial_match}</strong><span>partial</span></div>
                <div class="summary-item bad"><strong>{miss_count}</strong><span>miss</span></div>
                <div class="summary-item bad"><strong>{len(missing)}</strong><span>missing</span></div>
            </div>
            <div class="score-grid summary-metrics">{metric_html}</div>
        """

        file_path = base_dir / "eval.html"
        file_path.write_text(
            self._page(
                title="Eval Visualization",
                summary=summary,
                body="\n".join(blocks),
                status_options=[
                    ("all", "All"),
                    ("full_match", "Full match"),
                    ("partial_match", "Partial"),
                    ("miss", "Miss"),
                    ("missing", "Missing"),
                ],
            ),
            encoding="utf-8"
        )
        return file_path

    def _make_result_map(self, results: list[Any]) -> dict[str, dict]:
        result_map = {}
        for result in results:
            item = self._dict(result)
            query_id = item.get("query_id")
            if query_id is not None:
                result_map[str(query_id)] = item
        return result_map

    def _render_doc_table(
        self,
        retrieved_doc_ids: list[str],
        scores: list[float],
        docs: list[Any],
        label: set[str] | None = None
        ) -> str:

        if not retrieved_doc_ids:
            return '<div class="empty">No retrieved documents.</div>'

        rows = []
        seen = set()
        for index, doc_id in enumerate(retrieved_doc_ids):
            doc = self._dict(docs[index]) if index < len(docs) else {}
            payload = self._dict(doc.get("payload"))
            metadata = self._dict(payload.get("metadata"))
            legal_ground = self._dict(metadata.get("legal_ground"))
            score = scores[index] if index < len(scores) else doc.get("score")
            is_hit = label is not None and doc_id in label
            is_duplicate = doc_id in seen
            seen.add(doc_id)

            status = ""
            if label is not None:
                status = '<span class="pill hit">hit</span>' if is_hit else '<span class="pill miss">miss</span>'
            if is_duplicate:
                status += '<span class="pill duplicate">duplicate</span>'

            meta = self._meta([
                ("payload", payload.get("id")),
                ("document", metadata.get("document_id")),
                ("law", legal_ground.get("law_id")),
                ("authority", legal_ground.get("authority_level")),
                ("status", metadata.get("status")),
                ("published", self._date(legal_ground.get("published_date"))),
                ("effective", self._date(legal_ground.get("effective_date"))),
                ("expired", self._date(legal_ground.get("expired_date"))),
            ])

            rows.append(f"""
                <tr class="{'row-hit' if is_hit else ''}">
                    <td class="rank">{index + 1}</td>
                    <td>
                        <div class="doc-code">{self._html(doc_id)}</div>
                        <div class="doc-status">{status}</div>
                    </td>
                    <td class="score-cell">{self._score(score)}</td>
                    <td>{meta}</td>
                </tr>
                <tr class="doc-detail-row">
                    <td></td>
                    <td colspan="3">
                        {self._doc_detail(payload, metadata, legal_ground, doc)}
                    </td>
                </tr>
            """)

        return f"""
            <details class="doc-table-toggle">
                <summary>Retrieved documents ({len(retrieved_doc_ids)})</summary>
                <table class="doc-table">
                    <thead>
                        <tr>
                            <th>Rank</th>
                            <th>Retrieved code</th>
                            <th>Score</th>
                            <th>Metadata</th>
                        </tr>
                    </thead>
                    <tbody>{"".join(rows)}</tbody>
                </table>
            </details>
        """

    def _doc_detail(
        self,
        payload: dict,
        metadata: dict,
        legal_ground: dict,
        doc: dict
        ) -> str:

        text = payload.get("text")
        legal_text = legal_ground.get("text")
        if not text and not legal_text and not doc:
            return '<div class="empty small">No document payload. Run retrieval with --visualize to see text and metadata.</div>'

        metadata_json = json.dumps(metadata or doc, ensure_ascii=False, indent=2, default=str)
        return f"""
            <details>
                <summary>Document detail</summary>
                {f'<div class="block-title">Payload text</div><pre class="doc-text">{self._html(text)}</pre>' if text else ''}
                {f'<div class="block-title">Legal ground text</div><pre class="doc-text">{self._html(legal_text)}</pre>' if legal_text else ''}
                <div class="block-title">Raw metadata</div>
                <pre class="json-block">{self._html(metadata_json)}</pre>
            </details>
        """

    def _page(
        self,
        title: str,
        summary: str,
        body: str,
        status_options: list[tuple[str, str]]
        ) -> str:

        options = "\n".join(
            f'<option value="{value}">{label}</option>'
            for value, label in status_options
        )
        generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        return f"""<!doctype html>
<html lang="vi">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{self._html(title)}</title>
    <style>
        :root {{
            color-scheme: light;
            --bg: #f6f7f9;
            --panel: #ffffff;
            --text: #17202a;
            --muted: #667085;
            --line: #d8dee8;
            --accent: #2563eb;
            --good: #16803c;
            --warn: #a15c07;
            --bad: #b42318;
            --soft-good: #e9f7ef;
            --soft-warn: #fff4df;
            --soft-bad: #feeceb;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            margin: 0;
            background: var(--bg);
            color: var(--text);
            font-family: Arial, Helvetica, sans-serif;
            line-height: 1.5;
        }}
        header {{
            position: sticky;
            top: 0;
            z-index: 2;
            background: rgba(246, 247, 249, 0.96);
            border-bottom: 1px solid var(--line);
            backdrop-filter: blur(10px);
        }}
        .wrap {{
            width: min(1440px, calc(100% - 32px));
            margin: 0 auto;
        }}
        .topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding: 18px 0;
        }}
        h1 {{
            margin: 0;
            font-size: 24px;
            line-height: 1.2;
        }}
        .generated {{
            color: var(--muted);
            font-size: 13px;
            white-space: nowrap;
        }}
        .toolbar {{
            display: grid;
            grid-template-columns: minmax(240px, 1fr) 180px;
            gap: 12px;
            padding: 0 0 18px;
        }}
        input, select {{
            width: 100%;
            min-height: 40px;
            border: 1px solid var(--line);
            border-radius: 6px;
            background: var(--panel);
            color: var(--text);
            padding: 8px 12px;
            font: inherit;
        }}
        main {{
            padding: 20px 0 42px;
        }}
        .summary-grid, .score-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 12px;
            margin-bottom: 16px;
        }}
        .summary-item, .metric-card {{
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            padding: 14px;
        }}
        .summary-item strong {{
            display: block;
            font-size: 26px;
            line-height: 1.1;
        }}
        .summary-item span, .metric-label, .metric-value {{
            color: var(--muted);
            font-size: 13px;
        }}
        .summary-item.good strong {{ color: var(--good); }}
        .summary-item.warn strong {{ color: var(--warn); }}
        .summary-item.bad strong {{ color: var(--bad); }}
        .query-card {{
            background: var(--panel);
            border: 1px solid var(--line);
            border-radius: 8px;
            margin: 14px 0;
            overflow: hidden;
        }}
        .query-head {{
            display: grid;
            grid-template-columns: 1fr auto;
            gap: 20px;
            padding: 16px;
            border-bottom: 1px solid var(--line);
        }}
        .query-id {{
            color: var(--accent);
            font-size: 13px;
            font-weight: 700;
            margin-bottom: 6px;
        }}
        h2 {{
            margin: 0;
            font-size: 16px;
            line-height: 1.45;
            font-weight: 600;
            white-space: pre-wrap;
        }}
        .query-stats {{
            min-width: 130px;
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            gap: 6px;
            color: var(--muted);
            font-size: 13px;
        }}
        .query-stats.full_match span:first-child {{ color: var(--good); }}
        .query-stats.partial_match span:first-child {{ color: var(--warn); }}
        .query-stats.miss span:first-child, .query-stats.missing span:first-child {{ color: var(--bad); }}
        .score-grid {{
            padding: 16px 16px 0;
        }}
        .summary-metrics {{
            padding: 0;
        }}
        .metric-card {{
            padding: 12px;
        }}
        .metric-top {{
            display: flex;
            justify-content: space-between;
            gap: 12px;
            margin-bottom: 8px;
        }}
        .metric-value {{
            font-weight: 700;
            color: var(--text);
        }}
        .bar {{
            height: 8px;
            overflow: hidden;
            border-radius: 999px;
            background: #edf0f5;
        }}
        .bar span {{
            display: block;
            height: 100%;
            background: var(--accent);
        }}
        .label-block {{
            padding: 0 16px 16px;
        }}
        .block-title {{
            margin: 10px 0 6px;
            color: var(--muted);
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0;
        }}
        .chips, .meta-list, .doc-status {{
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
        }}
        .chip, .pill {{
            display: inline-flex;
            align-items: center;
            min-height: 24px;
            max-width: 100%;
            border-radius: 999px;
            border: 1px solid var(--line);
            padding: 3px 8px;
            background: #f9fafb;
            color: var(--text);
            font-size: 12px;
            overflow-wrap: anywhere;
        }}
        .chip.hit, .pill.hit {{
            color: var(--good);
            border-color: #a7d7b8;
            background: var(--soft-good);
        }}
        .chip.miss, .pill.miss {{
            color: var(--bad);
            border-color: #f3b5b0;
            background: var(--soft-bad);
        }}
        .pill.duplicate {{
            color: var(--warn);
            border-color: #f2cd86;
            background: var(--soft-warn);
        }}
        .doc-table {{
            width: 100%;
            border-collapse: collapse;
            table-layout: fixed;
        }}
        .doc-table th, .doc-table td {{
            padding: 10px 12px;
            border-top: 1px solid var(--line);
            vertical-align: top;
            text-align: left;
        }}
        .doc-table th {{
            color: var(--muted);
            background: #fbfcfe;
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0;
        }}
        .doc-table th:nth-child(1), .doc-table td:nth-child(1) {{ width: 72px; }}
        .doc-table th:nth-child(3), .doc-table td:nth-child(3) {{ width: 110px; }}
        .doc-table th:nth-child(4), .doc-table td:nth-child(4) {{ width: 44%; }}
        .rank, .score-cell {{
            color: var(--muted);
            font-variant-numeric: tabular-nums;
        }}
        .doc-code {{
            font-family: Consolas, Monaco, monospace;
            overflow-wrap: anywhere;
        }}
        .row-hit td {{
            background: var(--soft-good);
        }}
        .doc-detail-row td {{
            padding-top: 0;
            background: #fcfdff;
        }}
        details {{
            border-left: 3px solid var(--line);
            padding-left: 10px;
        }}
        summary {{
            cursor: pointer;
            color: var(--accent);
            font-size: 13px;
            font-weight: 700;
        }}
        .doc-table-toggle {{
            border-left: 0;
            padding-left: 0;
        }}
        .doc-table-toggle > summary {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 12px 16px;
            border-top: 1px solid var(--line);
            background: #fbfcfe;
        }}
        .doc-table-toggle > summary::after {{
            content: "Hide";
            color: var(--muted);
            font-size: 12px;
        }}
        .doc-table-toggle:not([open]) > summary::after {{
            content: "Show";
        }}
        pre {{
            margin: 0 0 10px;
            white-space: pre-wrap;
            overflow-wrap: anywhere;
            font-family: Consolas, Monaco, monospace;
            font-size: 13px;
        }}
        .doc-text, .json-block {{
            max-height: 420px;
            overflow: auto;
            border: 1px solid var(--line);
            border-radius: 6px;
            background: #ffffff;
            padding: 10px;
        }}
        .empty {{
            margin: 16px;
            padding: 14px;
            border: 1px dashed var(--line);
            border-radius: 8px;
            color: var(--muted);
            background: #fbfcfe;
        }}
        .empty.small {{
            margin: 0 0 10px;
            padding: 10px;
        }}
        @media (max-width: 760px) {{
            .wrap {{
                width: min(100% - 20px, 1440px);
            }}
            .topbar, .query-head {{
                grid-template-columns: 1fr;
                display: grid;
            }}
            .toolbar {{
                grid-template-columns: 1fr;
            }}
            .generated, .query-stats {{
                align-items: flex-start;
                white-space: normal;
            }}
            .doc-table {{
                display: block;
                overflow-x: auto;
            }}
            .doc-table th:nth-child(4), .doc-table td:nth-child(4) {{
                width: 360px;
            }}
        }}
    </style>
</head>
<body>
    <header>
        <div class="wrap">
            <div class="topbar">
                <h1>{self._html(title)}</h1>
                <div class="generated">Generated at {generated_at}</div>
            </div>
            <div class="toolbar">
                <input id="search" type="search" placeholder="Search query, code, text..." oninput="filterRows()">
                <select id="status" onchange="filterRows()">{options}</select>
            </div>
        </div>
    </header>
    <main class="wrap">
        {summary}
        <div id="content">{body}</div>
    </main>
    <script>
        function filterRows() {{
            const text = document.getElementById("search").value.toLowerCase();
            const status = document.getElementById("status").value;
            document.querySelectorAll("[data-query-card]").forEach((card) => {{
                const textMatched = card.innerText.toLowerCase().includes(text);
                const statusMatched = status === "all" || card.dataset.status === status;
                card.style.display = textMatched && statusMatched ? "" : "none";
            }});
        }}
    </script>
</body>
</html>
"""

    def _extra_metrics(self, detail: dict) -> str:
        ignore = {"query_id", "label", "retrieved_doc_ids", "hit_count", "is_full_match", "precision", "recall"}
        return "\n".join(
            self._metric(key, value)
            for key, value in detail.items()
            if key not in ignore and isinstance(value, int | float)
        )

    def _metric(self, label: str, value: float) -> str:
        try:
            score = float(value)
        except (TypeError, ValueError):
            score = 0.0
        width = max(0.0, min(score, 1.0)) * 100
        return f"""
            <div class="metric-card">
                <div class="metric-top">
                    <span class="metric-label">{self._html(label)}</span>
                    <span class="metric-value">{score:.4f}</span>
                </div>
                <div class="bar"><span style="width: {width:.2f}%"></span></div>
            </div>
        """

    def _chips(self, items: list[str], hit_items: set[str]) -> str:
        if not items:
            return '<div class="empty small">No expected references.</div>'
        return '<div class="chips">' + "".join(
            f'<span class="chip {"hit" if item in hit_items else "miss"}">{self._html(item)}</span>'
            for item in items
        ) + '</div>'

    def _meta(self, items: list[tuple[str, Any]]) -> str:
        chips = []
        for label, value in items:
            if value is None or value == "":
                continue
            chips.append(f'<span class="chip">{self._html(label)}: {self._html(value)}</span>')
        return '<div class="meta-list">' + "".join(chips) + '</div>' if chips else ""

    def _get_detail_docs(self, result: dict) -> list[Any]:
        detail_results = self._dict(result.get("detail_results"))
        return detail_results.get("results", []) or []

    def _dict(self, item: Any) -> dict:
        if item is None:
            return {}
        if hasattr(item, "model_dump"):
            return item.model_dump()
        if isinstance(item, dict):
            return item
        return {}

    def _score(self, value: Any) -> str:
        if value is None:
            return ""
        try:
            return f"{float(value):.4f}"
        except (TypeError, ValueError):
            return self._html(value)

    def _date(self, value: Any) -> str | None:
        if value is None:
            return None
        try:
            return datetime.fromtimestamp(int(value)).strftime("%Y-%m-%d")
        except (TypeError, ValueError, OSError):
            return str(value)

    def _html(self, value: Any) -> str:
        return escape(str(value), quote=True)
