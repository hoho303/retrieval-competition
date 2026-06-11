import csv
from collections import Counter
from html import escape
from pathlib import Path


TYPE_PATH = Path("results/predictions_type_id.csv")
DEFAULT_OUTPUT_PATH = Path("results/predictions_type_id_distribution.html")


def load_type_ids(path: str | Path = TYPE_PATH) -> list[int]:
    """Load type_id values from a one-column CSV file."""
    csv_path = Path(path)
    type_ids: list[int] = []

    with csv_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.reader(file)
        for line_number, row in enumerate(reader, start=1):
            if not row or not row[0].strip():
                continue

            try:
                type_ids.append(int(row[0]))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid type_id at {csv_path}:{line_number}: {row[0]!r}"
                ) from exc

    return type_ids


def get_type_id_stats(type_ids: list[int]) -> list[dict[str, float | int]]:
    """Return count and percentage for each type_id."""
    counts = Counter(type_ids)
    total = sum(counts.values())

    return [
        {
            "type_id": type_id,
            "count": count,
            "percent": count / total * 100 if total else 0,
        }
        for type_id, count in counts.items()
    ]


def save_type_id_chart(
    input_path: str | Path = TYPE_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    sort_by: str = "count",
    descending: bool = True,
    title: str = "type_id distribution",
) -> Path:
    """Save a standalone HTML bar chart for type_id statistics."""
    type_ids = load_type_ids(input_path)
    stats = get_type_id_stats(type_ids)

    if sort_by == "count":
        stats.sort(key=lambda item: (item["count"], item["type_id"]), reverse=descending)
    elif sort_by == "type_id":
        stats.sort(key=lambda item: item["type_id"], reverse=descending)
    else:
        raise ValueError("sort_by must be either 'count' or 'type_id'")

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(_render_chart_html(stats, title), encoding="utf-8")
    return output_file


def _render_chart_html(stats: list[dict[str, float | int]], title: str) -> str:
    total = sum(int(item["count"]) for item in stats)
    max_count = max((int(item["count"]) for item in stats), default=0)
    rows = []

    for item in stats:
        type_id = int(item["type_id"])
        count = int(item["count"])
        percent = float(item["percent"])
        width = count / max_count * 100 if max_count else 0

        rows.append(
            f"""
            <div class="chart-row">
                <div class="label">type_id {type_id}</div>
                <div class="bar-track" aria-label="type_id {type_id}: {count:,} rows">
                    <div class="bar-fill" style="width: {width:.4f}%"></div>
                </div>
                <div class="value">{count:,}</div>
                <div class="percent">{percent:.2f}%</div>
            </div>
            """
        )

    return f"""<!doctype html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>{escape(title)}</title>
    <style>
        :root {{
            color-scheme: light;
            font-family: Arial, Helvetica, sans-serif;
            background: #f6f7f9;
            color: #202327;
        }}

        body {{
            margin: 0;
            padding: 32px;
        }}

        main {{
            max-width: 1100px;
            margin: 0 auto;
        }}

        h1 {{
            margin: 0 0 8px;
            font-size: 28px;
            font-weight: 700;
        }}

        .summary {{
            margin: 0 0 24px;
            color: #5d6470;
            font-size: 15px;
        }}

        .chart {{
            display: grid;
            gap: 10px;
            padding: 20px;
            background: #ffffff;
            border: 1px solid #d9dde3;
            border-radius: 8px;
        }}

        .chart-row {{
            display: grid;
            grid-template-columns: 88px minmax(120px, 1fr) 92px 72px;
            align-items: center;
            gap: 12px;
            min-height: 28px;
            font-size: 14px;
        }}

        .label {{
            font-weight: 600;
            color: #30343a;
        }}

        .bar-track {{
            height: 18px;
            overflow: hidden;
            background: #eceff3;
            border-radius: 4px;
        }}

        .bar-fill {{
            height: 100%;
            min-width: 2px;
            background: linear-gradient(90deg, #2563eb, #14b8a6);
            border-radius: 4px;
        }}

        .value {{
            text-align: right;
            font-variant-numeric: tabular-nums;
        }}

        .percent {{
            text-align: right;
            color: #5d6470;
            font-variant-numeric: tabular-nums;
        }}

        @media (max-width: 720px) {{
            body {{
                padding: 16px;
            }}

            .chart {{
                padding: 14px;
            }}

            .chart-row {{
                grid-template-columns: 76px minmax(80px, 1fr) 76px;
            }}

            .percent {{
                display: none;
            }}
        }}
    </style>
</head>
<body>
    <main>
        <h1>{escape(title)}</h1>
        <p class="summary">{total:,} rows across {len(stats):,} unique type_id values.</p>
        <section class="chart" aria-label="type_id bar chart">
            {"".join(rows)}
        </section>
    </main>
</body>
</html>
"""


if __name__ == "__main__":
    chart_path = save_type_id_chart()
    print(f"Saved chart to {chart_path}")
