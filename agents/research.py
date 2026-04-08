"""Supervisor delegation tool for the Researcher ACP agent."""
import asyncio
import concurrent.futures

from acp_sdk.client import Client as ACPClient
from acp_sdk.models import Message, MessagePart
from langchain_core.tools import tool

from config import ACP_BASE_URL, ACP_HEADERS


async def _call_researcher(request: str) -> str:
    async with ACPClient(base_url=ACP_BASE_URL, headers=ACP_HEADERS) as client:
        run = await client.run_sync(
            agent="researcher",
            input=[Message(role="user", parts=[MessagePart(content=request)])],
        )
        return run.output[-1].parts[0].content


def _run_async(coro):
    """Run an async coroutine safely from a sync context."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


@tool
def research(request: str) -> str:
    """Conducts research according to the provided plan or request via the Researcher ACP agent.
    Uses web_search, read_url, and knowledge_search tools through SearchMCP.
    Returns detailed findings with sources."""
    return _run_async(_call_researcher(request))
