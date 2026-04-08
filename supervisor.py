"""Supervisor agent — orchestrates Planner, Researcher, Critic via ACP,
and saves reports via ReportMCP."""
import asyncio
import concurrent.futures

from fastmcp import Client as MCPClient
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from config import Settings, SUPERVISOR_PROMPT, REPORT_MCP_URL
from agents.planner import plan
from agents.research import research
from agents.critic import critique


# ---------------------------------------------------------------------------
# save_report: delegates to ReportMCP (port 8902), HITL gated
# ---------------------------------------------------------------------------

async def _mcp_save_report(filename: str, content: str) -> str:
    async with MCPClient(REPORT_MCP_URL) as mcp_client:
        result = await mcp_client.call_tool("save_report", {"filename": filename, "content": content})
        return str(result)


def _run_async(coro):
    """Run async coroutine safely from a sync context."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


@tool
def save_report(filename: str, content: str) -> str:
    """Saves a markdown report via ReportMCP to the output directory.
    Returns the full path to the created file."""
    return _run_async(_mcp_save_report(filename, content))


# ---------------------------------------------------------------------------
# Supervisor factory
# ---------------------------------------------------------------------------

def create_supervisor():
    model = ChatOpenAI(
        model=Settings.model_name,
        api_key=Settings.api_key.get_secret_value(),
    )
    supervisor = create_agent(
        model=model,
        tools=[plan, research, critique, save_report],
        system_prompt=SUPERVISOR_PROMPT,
        middleware=[
            HumanInTheLoopMiddleware(interrupt_on={"save_report": True}),
        ],
        checkpointer=InMemorySaver(),
    )
    return supervisor
