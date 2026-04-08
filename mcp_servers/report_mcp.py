"""
ReportMCP — MCP server for saving research reports.

Tools:    save_report
Resource: resource://output-dir
Port:     8902
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastmcp import FastMCP

from config import Settings

mcp = FastMCP(name="ReportMCP")


@mcp.resource("resource://output-dir")
def output_dir_info() -> str:
    """Path to the output directory and list of saved reports."""
    output_dir = Settings.output_dir
    os.makedirs(output_dir, exist_ok=True)
    abs_path = os.path.abspath(output_dir)
    try:
        files = [f for f in os.listdir(output_dir) if f.endswith(".md")]
    except OSError:
        files = []
    return json.dumps({"path": abs_path, "reports": sorted(files)})


@mcp.tool
def save_report(filename: str, content: str) -> str:
    """Save a markdown research report to the output directory.

    Args:
        filename: File name for the report (e.g. 'rag_comparison.md')
        content: Full markdown content of the report
    """
    os.makedirs(Settings.output_dir, exist_ok=True)
    path = os.path.join(Settings.output_dir, filename)
    with open(path, "wt", encoding="utf-8") as f:
        f.write(content)
    return os.path.abspath(path)


if __name__ == "__main__":
    asyncio.run(mcp.run_async(
        transport="streamable-http",
        host=Settings.report_mcp_host,
        port=Settings.report_mcp_port,
    ))
