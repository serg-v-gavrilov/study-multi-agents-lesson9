"""
SearchMCP — MCP server providing web and knowledge-base search tools.

Tools:   web_search, read_url, knowledge_search
Resource: resource://knowledge-base-stats
Port:    8901
"""
import asyncio
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import trafilatura
from ddgs import DDGS
from fastmcp import FastMCP

from config import Settings, SEARCH_ENGINE
from retriever import retrieve_and_rerank

mcp = FastMCP(name="SearchMCP")


@mcp.resource("resource://knowledge-base-stats")
def knowledge_base_stats() -> str:
    """Number of ingested documents and index last-updated date."""
    from pathlib import Path
    index_dir = Path(Settings.index_dir)
    if not index_dir.exists():
        return json.dumps({"error": "Index not found. Run ingest.py first."})
    chunks_path = index_dir / "chunks.pkl"
    doc_count = 0
    last_updated = None
    if chunks_path.exists():
        import pickle
        with open(chunks_path, "rb") as f:
            chunks = pickle.load(f)
        doc_count = len(chunks)
        import datetime
        last_updated = datetime.datetime.fromtimestamp(
            chunks_path.stat().st_mtime
        ).isoformat()
    return json.dumps({
        "document_chunks": doc_count,
        "last_updated": last_updated,
        "index_dir": str(index_dir.resolve()),
    })


@mcp.tool
def web_search(query: str) -> str:
    """Perform a web search and return results with title, URL, and snippet.
    Use for finding current information not covered by the knowledge base.

    Args:
        query: Search query string
    """
    try:
        results = DDGS().text(query, max_results=Settings.max_search_results, backend=SEARCH_ENGINE)
        if results is None:
            return "web_search error: failed to fetch results"
        for item in results:
            if "body" in item:
                item["body"] = item["body"][:Settings.max_url_content_length]
        return json.dumps(results, ensure_ascii=False)
    except Exception as e:
        return f"web_search error: {type(e).__name__}: {e}"


@mcp.tool
def read_url(url: str) -> str:
    """Load and return the text content of a web page.

    Args:
        url: The URL to fetch
    """
    try:
        downloaded = trafilatura.fetch_url(url)
        if downloaded is None:
            return "read_url error: failed to fetch URL"
        text = trafilatura.extract(downloaded)
        if text is None:
            return "read_url error: failed to extract text"
        return text[:Settings.max_url_content_length]
    except Exception as e:
        return f"read_url error: {type(e).__name__}: {e}"


@mcp.tool
def knowledge_search(query: str) -> str:
    """Search the local knowledge base using hybrid semantic + BM25 retrieval with reranking.
    Use this FIRST for questions that may be covered by the loaded documents.

    Args:
        query: Search query string
    """
    try:
        docs = retrieve_and_rerank(query)
        if not docs:
            return "knowledge_search: no relevant documents found"
        results = []
        for i, doc in enumerate(docs, 1):
            source = os.path.basename(doc.metadata.get("source", "unknown"))
            page = doc.metadata.get("page", "?")
            results.append(f"[{i}] Source: {source}, Page: {page}\n{doc.page_content}")
        return "\n\n".join(results)
    except FileNotFoundError as e:
        return f"knowledge_search error: {e}"
    except Exception as e:
        return f"knowledge_search error: {type(e).__name__}: {e}"


if __name__ == "__main__":
    asyncio.run(mcp.run_async(
        transport="streamable-http",
        host=Settings.search_mcp_host,
        port=Settings.search_mcp_port,
    ))
