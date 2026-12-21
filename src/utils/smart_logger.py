"""Zero-dependency tabulated Markdown & CSV pipeline logger for EdgeDefect-Ops."""

from __future__ import annotations

import csv
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

DEFAULT_LOG_DIR = Path("results/logs")


def get_report_path(report_path: Path | None = None) -> Path:
    """Resolve active session report path from arg, env var, or default latest file."""
    if report_path is not None:
        return Path(report_path)
    env_path = os.getenv("PIPELINE_REPORT_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_LOG_DIR / "latest_report.md"


def _sync_latest(source: Path) -> None:
    latest = source.parent / "latest_report.md"
    if source.resolve() != latest.resolve():
        latest.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")


def init_report(
    report_path: Path | None = None,
    title: str = "EdgeDefect-Ops Smart Pipeline Report",
) -> Path:
    """Create a fresh tabulated report header at the start of a pipeline run."""
    target = get_report_path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    header = "\n".join(
        [
            f"# {title}",
            "",
            f"- **Generated:** {ts}",
            f"- **Report File:** `{target}`",
            "",
            "---",
            "",
        ]
    )
    target.write_text(header, encoding="utf-8")
    _sync_latest(target)
    return target


def format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render a list of row dicts as a clean aligned GitHub-flavored Markdown table."""
    if not rows:
        return "_No rows recorded._"

    headers: list[str] = []
    for row in rows:
        for key in row:
            if key not in headers:
                headers.append(key)

    str_rows = [[str(row.get(h, "")) for h in headers] for row in rows]
    widths = [max(len(h), *(len(r[idx]) for r in str_rows)) for idx, h in enumerate(headers)]

    def fmt_line(vals: list[str]) -> str:
        padded = [v.ljust(widths[i]) for i, v in enumerate(vals)]
        return "| " + " | ".join(padded) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    lines = [fmt_line(headers), sep, *(fmt_line(r) for r in str_rows)]
    return "\n".join(lines)


def append_table_section(
    phase: str,
    rows: list[dict[str, Any]],
    subtitle: str = "",
    report_path: Path | None = None,
    csv_name: str | None = None,
) -> Path:
    """Append a tabulated Markdown section (and optional CSV) for a pipeline phase."""
    target = get_report_path(report_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        init_report(target)

    ts = datetime.now(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [f"## {phase}", f"_Logged at {ts}_", ""]
    if subtitle:
        lines.extend([subtitle, ""])

    lines.append(format_markdown_table(rows))
    lines.extend(["", "---", ""])

    with target.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines))

    if csv_name and rows:
        headers: list[str] = []
        for row in rows:
            for key in row:
                if key not in headers:
                    headers.append(key)
        csv_path = target.parent / csv_name
        with csv_path.open("w", newline="", encoding="utf-8") as cfh:
            writer = csv.DictWriter(cfh, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)

    _sync_latest(target)
    return target
