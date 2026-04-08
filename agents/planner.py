"""Supervisor delegation tool for the Planner ACP agent."""
import asyncio
import concurrent.futures

from acp_sdk.client import Client as ACPClient
from acp_sdk.models import Message, MessagePart
from langchain_core.tools import tool

from config import ACP_BASE_URL, ACP_HEADERS
from schemas import ResearchPlan


async def _call_planner(request: str) -> str:
    async with ACPClient(base_url=ACP_BASE_URL, headers=ACP_HEADERS) as client:
        run = await client.run_sync(
            agent="planner",
            input=[Message(role="user", parts=[MessagePart(content=request)])],
        )
        return run.output[-1].parts[0].content


def _run_async(coro):
    """Run an async coroutine safely from a sync context."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


@tool
def plan(request: str) -> str:
    """Decomposes the user request into a structured ResearchPlan via the Planner ACP agent.
    Planner does preliminary search to understand the domain before decomposing the task.
    Returns a JSON-serialized ResearchPlan."""
    content = _run_async(_call_planner(request))

    try:
        structured = ResearchPlan.model_validate_json(content)
        print(f"\n  📎 ResearchPlan(\n"
              f"       goal={structured.goal!r},\n"
              f"       search_queries={structured.search_queries},\n"
              f"       sources_to_check={structured.sources_to_check},\n"
              f"       output_format={structured.output_format!r}\n"
              f"     )")
    except Exception:
        pass

    return content
