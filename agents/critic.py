"""Supervisor delegation tool for the Critic ACP agent."""
import asyncio
import concurrent.futures

from acp_sdk.client import Client as ACPClient
from acp_sdk.models import Message, MessagePart
from langchain_core.tools import tool

from config import ACP_BASE_URL, ACP_HEADERS
from schemas import CritiqueResult



async def _call_critic(findings: str) -> str:
    async with ACPClient(base_url=ACP_BASE_URL, headers=ACP_HEADERS) as client:
        run = await client.run_sync(
            agent="critic",
            input=[Message(role="user", parts=[MessagePart(content=findings)])],
        )
        return run.output[-1].parts[0].content


def _run_async(coro):
    """Run an async coroutine safely from a sync context."""
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(asyncio.run, coro)
        return future.result()


@tool
def critique(findings: str) -> str:
    """Evaluates the quality of research findings via the Critic ACP agent.
    Critic independently verifies freshness, completeness, and structure through SearchMCP.
    Returns a JSON-serialized CritiqueResult with verdict APPROVE or REVISE."""
    content = _run_async(_call_critic(findings))

    try:
        structured = CritiqueResult.model_validate_json(content)
        verdict_icon = "✅" if structured.verdict == "APPROVE" else "🔄"
        print(f"\n  📎 CritiqueResult(\n"
              f"       verdict={structured.verdict!r},\n"
              f"       is_fresh={structured.is_fresh},\n"
              f"       is_complete={structured.is_complete},\n"
              f"       is_well_structured={structured.is_well_structured},\n"
              f"       strengths={structured.strengths},\n"
              f"       gaps={structured.gaps},\n"
              f"       revision_requests={structured.revision_requests}\n"
              f"     ) {verdict_icon}")
    except Exception:
        pass

    return content
